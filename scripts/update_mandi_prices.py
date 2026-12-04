import os
import time
import logging
import requests
import pandas as pd
from datetime import datetime
from apscheduler.schedulers.blocking import BlockingScheduler
import pytz
from dotenv import load_dotenv

# Load DATA_GOV_IN_API_KEY from the project .env file (never hardcode keys).
load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MandiPricePipeline:
    """
    Data Collection Pipeline for AgriSense Market Agent.
    Fetches daily wholesale prices from Agmarknet (via data.gov.in API) with pagination,
    cleans the data, removes duplicates, and generates a Market Agent compatible CSV.
    """
    def __init__(self, output_csv="knowledge_base/source_docs/mandi_prices.csv"):
        # Use absolute path to ensure it always saves to the correct backend folder
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.output_csv = os.path.join(base_dir, output_csv)
        
        os.makedirs(os.path.dirname(self.output_csv), exist_ok=True)
        
        # API key must come from the environment / .env file only.
        # (A key was previously hardcoded here as a fallback — approved fix item 4.)
        self.api_key = os.getenv("DATA_GOV_IN_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "DATA_GOV_IN_API_KEY is not set. Add it to your .env file "
                "(see how_to_run.txt). API keys must never be hardcoded."
            )
        self.base_api_url = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
        
        # Standard browser headers to bypass government API firewall blocks
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json"
        }

    def fetch_data(self) -> pd.DataFrame:
        """Step 1: Fetch raw data with automatic pagination, retries, and backoff."""
        logger.info("Fetching live Mandi prices from Agmarknet open data portal...")
        all_records = []
        limit = 500  # Reduced to 500 to guarantee fast API responses and prevent timeouts
        offset = 0
        max_retries = 3
        
        while True:
            url = f"{self.base_api_url}?api-key={self.api_key}&format=json&limit={limit}&offset={offset}"
            # Mask API key for diagnostic logging
            masked_url = f"{self.base_api_url}?api-key=HIDDEN_KEY&format=json&limit={limit}&offset={offset}"
            
            attempt = 0
            success = False
            records = []
            
            while attempt < max_retries and not success:
                start_time = time.time()
                try:
                    logger.info(f"Requesting offset {offset} (Attempt {attempt + 1}/{max_retries}) | URL: {masked_url}")
                    response = requests.get(url, headers=self.headers, timeout=60)
                    response.raise_for_status()
                    data = response.json()
                    
                    req_time = time.time() - start_time
                    records = data.get('records', [])
                    success = True
                    logger.info(f"Success! Received {len(records)} records in {req_time:.2f}s.")
                    
                except Exception as e:
                    attempt += 1
                    req_time = time.time() - start_time
                    logger.warning(f"Attempt {attempt} failed after {req_time:.2f}s: {e}")
                    
                    if attempt < max_retries:
                        backoff_time = 2 ** attempt  # Exponential backoff: 2s, 4s, 8s...
                        logger.info(f"Applying exponential backoff. Waiting {backoff_time}s before retrying...")
                        time.sleep(backoff_time)
                    else:
                        logger.error(f"Failed to fetch data at offset {offset} after {max_retries} attempts.")
            
            if not success:
                logger.warning("Breaking pagination loop due to persistent failures. Proceeding with collected data.")
                break
                
            if not records:
                logger.info("No more records found. Pagination complete.")
                break
                
            all_records.extend(records)
            
            # If the returned records are less than the limit, we've reached the end
            if len(records) < limit:
                logger.info("Received fewer records than the limit. Pagination complete.")
                break
                
            offset += limit
            time.sleep(1) # Be polite to the API rate limits
                
        if not all_records:
            logger.warning("No records fetched across all attempts. Aborting pipeline to protect existing data.")
            return pd.DataFrame()
            
        df = pd.DataFrame(all_records)
        logger.info(f"Successfully fetched a total of {len(df)} raw records.")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Step 2: Clean, format, and deduplicate the data."""
        if df.empty:
            return df
            
        logger.info("Cleaning and structuring data...")
        
        column_mapping = {
            'state': 'state',
            'district': 'district',
            'market': 'market',
            'commodity': 'crop',
            'modal_price': 'price'
        }
        
        df = df.rename(columns=column_mapping)
        
        required_cols = ['state', 'district', 'market', 'crop', 'price']
        available_cols = [col for col in required_cols if col in df.columns]
        df = df[available_cols].copy()

        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df = df.dropna(subset=['price', 'crop', 'district'])

        for col in ['state', 'district', 'market', 'crop']:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.title()

        original_count = len(df)
        df = df.sort_values(by='price', ascending=False)
        df = df.drop_duplicates(subset=['state', 'district', 'market', 'crop'], keep='first')
        
        logger.info(f"Removed {original_count - len(df)} duplicate/sub-optimal entries.")

        df['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        return df

    def save_to_csv(self, df: pd.DataFrame):
        """Step 3: Save the clean dataset."""
        if df.empty:
            logger.error("Dataframe is empty. Aborting CSV write to preserve existing data.")
            return

        try:
            df.to_csv(self.output_csv, index=False, encoding='utf-8')
            logger.info(f"✅ Successfully updated Market Agent CSV: {self.output_csv}")
            logger.info(f"Total valid entries ready for inference: {len(df)}")
        except Exception as e:
            logger.error(f"Failed to write CSV: {e}")

    def run_pipeline(self):
        """Orchestrates the data collection flow."""
        raw_df = self.fetch_data()
        clean_df = self.clean_data(raw_df)
        self.save_to_csv(clean_df)

def job():
    logger.info("--- Starting Scheduled Mandi Price Update ---")
    pipeline = MandiPricePipeline()
    pipeline.run_pipeline()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AgriSense Mandi Data Pipeline")
    parser.add_argument('--schedule', action='store_true', help="Run in continuous schedule mode")
    args = parser.parse_args()

    if args.schedule:
        # Schedule the update every day at 02:00 AM IST
        tz = pytz.timezone('Asia/Kolkata')
        scheduler = BlockingScheduler(timezone=tz)
        scheduler.add_job(job, 'cron', hour=2, minute=0)
        
        logger.info("Starting Pipeline in Scheduled Mode. Will update daily at 02:00 AM IST.")
        job() # Run immediately once on startup
        
        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("Scheduler manually stopped.")
    else:
        logger.info("Running manual one-off pipeline execution...")
        job()