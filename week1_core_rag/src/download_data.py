"""
SEC Filing Downloader with robust error handling.
Downloads 10-K filings from SEC EDGAR API.
"""

import time
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
from loguru import logger

from config import get_settings


@dataclass
class FilingInfo:
    """Information about a downloaded filing."""
    company: str
    cik: str
    filing_type: str
    filepath: Path
    accession_number: str


class SECDownloader:
    """
    Downloads SEC filings from EDGAR with retry logic and rate limiting.

    Follows SEC's fair access guidelines:
    - Identifies with User-Agent header
    - Rate limits requests to avoid overwhelming servers
    - Uses exponential backoff on failures
    """

    def __init__(self):
        self.settings = get_settings()
        self.settings.ensure_directories()

        self.base_url = "https://data.sec.gov"
        self.archives_url = "https://www.sec.gov/Archives/edgar/data"

        self.headers = {
            "User-Agent": self.settings.sec_user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json, text/html"
        }

        self.client = httpx.Client(
            headers=self.headers,
            timeout=30.0,
            follow_redirects=True
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.client.close()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException))
    )
    def _fetch_url(self, url: str) -> httpx.Response:
        """Fetch URL with retry logic."""
        response = self.client.get(url)
        response.raise_for_status()
        return response

    def _rate_limit(self) -> None:
        """Apply rate limiting between requests."""
        time.sleep(self.settings.sec_rate_limit_delay)

    def get_company_filings_index(self, cik: str) -> Optional[dict]:
        """
        Get the filings index for a company.

        Args:
            cik: Company CIK number (with or without leading zeros)

        Returns:
            Dictionary containing filings information, or None on failure
        """
        # Normalize CIK to 10 digits with leading zeros
        cik_padded = cik.zfill(10)

        url = f"{self.base_url}/submissions/CIK{cik_padded}.json"
        logger.info(f"Fetching filings index for CIK {cik_padded}")

        try:
            response = self._fetch_url(url)
            self._rate_limit()
            return response.json()
        except Exception as e:
            logger.error(f"Failed to fetch filings index for CIK {cik}: {e}")
            return None

    def find_latest_filing(
        self,
        filings_data: dict,
        filing_type: str = "10-K"
    ) -> Optional[Tuple[str, str]]:
        """
        Find the latest filing of a specific type.

        Args:
            filings_data: Company filings data from SEC API
            filing_type: Type of filing to find (e.g., "10-K", "10-Q")

        Returns:
            Tuple of (accession_number, primary_document) or None
        """
        recent_filings = filings_data.get("filings", {}).get("recent", {})

        forms = recent_filings.get("form", [])
        accession_numbers = recent_filings.get("accessionNumber", [])
        primary_docs = recent_filings.get("primaryDocument", [])

        for i, form in enumerate(forms):
            if form == filing_type:
                return accession_numbers[i], primary_docs[i]

        return None

    def download_filing(
        self,
        cik: str,
        company_symbol: str,
        filing_type: str = "10-K"
    ) -> Optional[FilingInfo]:
        """
        Download a specific filing for a company.

        Args:
            cik: Company CIK number
            company_symbol: Ticker symbol for filename
            filing_type: Type of filing to download

        Returns:
            FilingInfo if successful, None otherwise
        """
        logger.info(f"Downloading {filing_type} for {company_symbol} (CIK: {cik})")

        # Get filings index
        filings_data = self.get_company_filings_index(cik)
        if not filings_data:
            return None

        # Find the latest filing
        filing_info = self.find_latest_filing(filings_data, filing_type)
        if not filing_info:
            logger.warning(f"No {filing_type} found for {company_symbol}")
            return None

        accession_number, primary_doc = filing_info
        accession_clean = accession_number.replace("-", "")
        cik_clean = cik.lstrip("0")

        # Build document URL
        doc_url = f"{self.archives_url}/{cik_clean}/{accession_clean}/{primary_doc}"

        logger.info(f"Downloading from: {doc_url}")

        try:
            response = self._fetch_url(doc_url)
            self._rate_limit()

            # Save to file
            filepath = self.settings.raw_data_dir / f"{company_symbol}_{filing_type}.html"
            filepath.write_text(response.text, encoding="utf-8")

            logger.success(f"Downloaded {company_symbol} {filing_type} to {filepath}")

            return FilingInfo(
                company=company_symbol,
                cik=cik,
                filing_type=filing_type,
                filepath=filepath,
                accession_number=accession_number
            )

        except Exception as e:
            logger.error(f"Failed to download {company_symbol} {filing_type}: {e}")
            return None

    def download_multiple(
        self,
        companies: List[Tuple[str, str]],
        filing_type: str = "10-K"
    ) -> List[FilingInfo]:
        """
        Download filings for multiple companies.

        Args:
            companies: List of (CIK, symbol) tuples
            filing_type: Type of filing to download

        Returns:
            List of successfully downloaded FilingInfo objects
        """
        results = []

        for cik, symbol in companies:
            filing = self.download_filing(cik, symbol, filing_type)
            if filing:
                results.append(filing)

        logger.info(f"Downloaded {len(results)}/{len(companies)} filings")
        return results


# Default companies to download
DEFAULT_COMPANIES = [
    ("0000320193", "AAPL"),   # Apple
    ("0001018724", "AMZN"),   # Amazon
    ("0001652044", "GOOGL"),  # Alphabet
    ("0000789019", "MSFT"),   # Microsoft
    ("0001318605", "TSLA"),   # Tesla
]


def main():
    """Download SEC filings for default companies."""
    logger.add(
        "logs/download_{time}.log",
        rotation="1 day",
        retention="7 days",
        level="INFO"
    )

    logger.info("Starting SEC filing download")

    with SECDownloader() as downloader:
        results = downloader.download_multiple(DEFAULT_COMPANIES)

    logger.info(f"\nDownload Summary:")
    logger.info(f"  Total companies: {len(DEFAULT_COMPANIES)}")
    logger.info(f"  Successful downloads: {len(results)}")

    for filing in results:
        logger.info(f"  - {filing.company}: {filing.filepath}")

    if len(results) == len(DEFAULT_COMPANIES):
        logger.success("All filings downloaded successfully!")
    else:
        failed = set(c[1] for c in DEFAULT_COMPANIES) - set(f.company for f in results)
        logger.warning(f"Failed to download: {failed}")


if __name__ == "__main__":
    main()
