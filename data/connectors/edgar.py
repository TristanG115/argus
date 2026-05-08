"""
data/connectors/edgar.py
========================
Argus Phase 1 — SEC EDGAR Connector

Free government resource. STRICT rate limit: 10 req/sec maximum per SEC policy.
IP blocks are issued for violations. UsageMeter enforces this via per_second limit.

Fetches:
    - Form 4: Insider transaction filings (Section 16 officers, directors, >10% holders)
    - Form 8-K: Material event disclosures

Available_time note (CRITICAL — see thesis Section 4.7):
    Form 4 has TWO dates:
        - Period of report (transaction_date): when the insider transacted
        - Filed date (filing_date): when the Form 4 was submitted to SEC

    available_time MUST be the filing_date.
    Using transaction_date as available_time is look-ahead leakage:
    the market did not know about the transaction until the filing was public.

    Statutory filing deadline: 2 business days after the transaction.
    In practice, filings arrive 0-5+ days after transactions.
    Congressional STOCK Act: 30-45 day mandatory delay applies separately.
"""

import os
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlencode

import httpx

from data.connectors.base import BaseConnector, ConnectorError, DataRecord

EDGAR_BASE = "https://data.sec.gov"
EDGAR_EFTS = "https://efts.sec.gov"

# SEC requires identifying yourself in the User-Agent header
SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "ArgusResearchSystem research@argus.local"  # Update with real email for production
)


class EDGARConnector(BaseConnector):
    """
    Fetches SEC Form 4 (insider transactions) and Form 8-K (material events)
    from the EDGAR REST API.

    Rate limiting: 10 req/sec MAXIMUM per SEC policy.
    UsageMeter enforces this via per_second: 10 in budget.yaml.
    Additional sleep between requests is added as defense-in-depth.
    """

    SOURCE_NAME = "edgar"

    # Minimum sleep between EDGAR requests (defense-in-depth beyond UsageMeter)
    MIN_REQUEST_INTERVAL_S = 0.12  # ~8 req/sec — safely under 10/sec limit

    def __init__(self, meter, enabled: bool = True):
        super().__init__(meter, enabled)
        self._last_request_time: float = 0.0

    def fetch(
        self,
        ticker: str = None,
        cik: str = None,
        form_type: str = "4",
        start: str = None,
        end: str = None,
        max_results: int = 100,
    ) -> list[DataRecord]:
        """
        Fetch filings for a ticker or CIK.

        Parameters
        ----------
        ticker : str
            Stock ticker. Used to look up CIK if cik not provided.
        cik : str
            SEC CIK number (10-digit zero-padded). If not provided, looked up from ticker.
        form_type : str
            "4" for insider transactions, "8-K" for material events.
        """
        if not ticker and not cik:
            raise ConnectorError("Either ticker or cik must be provided")

        if not cik and ticker:
            cik = self._lookup_cik(ticker)
            if not cik:
                self.log.warning("edgar.cik_not_found", ticker=ticker)
                return []

        # Fetch filing list
        filings = self._get_filings(cik, form_type, start, end, max_results)
        records = []
        for filing in filings:
            try:
                record = self._parse_filing(filing, ticker, cik, form_type)
                if record:
                    records.append(record)
            except Exception as e:
                self.log.warning(
                    "edgar.parse_error",
                    accession=filing.get("accessionNumber"), error=str(e)
                )

        self.log.info(
            "edgar.fetch_complete",
            ticker=ticker, cik=cik, form_type=form_type,
            filings_found=len(filings), records=len(records),
        )
        return records

    def _lookup_cik(self, ticker: str) -> Optional[str]:
        """Look up CIK for a ticker from EDGAR company search."""
        self._rate_limit_sleep()
        url = f"{EDGAR_BASE}/submissions/CIK"
        # Use EDGAR full-text search to find by ticker
        search_url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={ticker}&type=&dateb=&owner=include&count=10&search_text=&action=getcompany"

        # Prefer the direct ticker-to-CIK mapping endpoint
        try:
            resp = self._request(
                f"{EDGAR_EFTS}/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2020-01-01&forms=4&hits.hits._source=period_of_report",
                call_type="cik_lookup",
                headers={"User-Agent": SEC_USER_AGENT},
            )
            # Try the company tickers JSON (maintained by SEC)
            tickers_resp = self._edgar_get(
                "https://www.sec.gov/files/company_tickers.json"
            )
            if tickers_resp.status_code == 200:
                data = tickers_resp.json()
                for _, entry in data.items():
                    if entry.get("ticker", "").upper() == ticker.upper():
                        return str(entry["cik_str"]).zfill(10)
        except Exception as e:
            self.log.warning("edgar.cik_lookup_failed", ticker=ticker, error=str(e))
        return None

    def _get_filings(
        self, cik: str, form_type: str, start: Optional[str],
        end: Optional[str], max_results: int
    ) -> list[dict]:
        """Fetch filing metadata list for a CIK."""
        self._rate_limit_sleep()
        cik_padded = str(cik).zfill(10)
        url = f"{EDGAR_BASE}/submissions/CIK{cik_padded}.json"

        resp = self._request(
            url,
            call_type=f"submissions_{form_type}",
            headers={"User-Agent": SEC_USER_AGENT},
        )
        if resp.status_code != 200:
            raise ConnectorError(f"EDGAR submissions {resp.status_code} for CIK {cik}")

        data = resp.json()
        filings_data = data.get("filings", {}).get("recent", {})

        # Zip the arrays into records
        n = len(filings_data.get("form", []))
        filings = []
        for i in range(n):
            form = filings_data.get("form", [])[i]
            if form != form_type:
                continue
            filed_date = filings_data.get("filingDate", [""])[i]
            period = filings_data.get("reportDate", [""])[i]

            # Date filter
            if start and filed_date < start:
                continue
            if end and filed_date > end:
                continue

            filings.append({
                "form":             form,
                "accessionNumber":  filings_data.get("accessionNumber", [""])[i],
                "filingDate":       filed_date,
                "reportDate":       period,
                "primaryDocument":  filings_data.get("primaryDocument", [""])[i],
            })

            if len(filings) >= max_results:
                break

        return filings

    def _parse_filing(
        self, filing: dict, ticker: Optional[str], cik: str, form_type: str
    ) -> Optional[DataRecord]:
        """Convert a filing metadata dict into a DataRecord."""
        filing_date_str = filing.get("filingDate", "")
        period_str = filing.get("reportDate", "")

        if not filing_date_str:
            return None

        filing_dt = datetime.fromisoformat(filing_date_str).replace(tzinfo=timezone.utc)

        # CRITICAL: available_time = filing_date, NOT transaction/period date
        # See module docstring for why this matters
        if period_str:
            try:
                period_dt = datetime.fromisoformat(period_str).replace(tzinfo=timezone.utc)
                event_dt = period_dt
            except ValueError:
                event_dt = filing_dt
        else:
            event_dt = filing_dt

        # Ensure event_time <= available_time (filing is always after or on transaction)
        # If the filing date is before the period (shouldn't happen, but guard it)
        if filing_dt < event_dt:
            filing_dt = event_dt

        return DataRecord(
            source=self.SOURCE_NAME,
            record_type=f"form{form_type.replace('-', '')}",
            ticker=ticker,
            event_time=event_dt,
            available_time=filing_dt,  # <-- Filing date, not transaction date
            raw_id=filing.get("accessionNumber"),
            payload={
                "cik":              cik,
                "form_type":        form_type,
                "accession_number": filing.get("accessionNumber"),
                "filing_date":      filing_date_str,
                "period_of_report": period_str,
                "primary_document": filing.get("primaryDocument"),
                "filer_name":       None,   # Populated by detailed filing parse
                "transaction_type": None,   # Form 4 only — populated by detail parse
                "shares":           None,   # Form 4 only
                "price_per_share":  None,   # Form 4 only
                "payload_json":     str(filing),
            },
        )

    def _edgar_get(self, url: str) -> httpx.Response:
        """Low-level EDGAR GET with SEC-required headers and rate limiting."""
        self._rate_limit_sleep()
        with httpx.Client(timeout=15.0) as client:
            return client.get(url, headers={"User-Agent": SEC_USER_AGENT})

    def _rate_limit_sleep(self) -> None:
        """
        Defense-in-depth sleep between EDGAR requests.
        UsageMeter handles the per_second gate; this adds a floor.
        """
        elapsed = time.perf_counter() - self._last_request_time
        if elapsed < self.MIN_REQUEST_INTERVAL_S:
            time.sleep(self.MIN_REQUEST_INTERVAL_S - elapsed)
        self._last_request_time = time.perf_counter()
