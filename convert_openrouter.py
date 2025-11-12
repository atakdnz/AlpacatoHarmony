import os
import sys
import json
import time
import pandas as pd
import requests
from dotenv import load_dotenv
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from datetime import datetime

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

# Configuration
OPENROUTER_API_KEYS = [
    os.getenv("OPENROUTER_API_KEY_1"),
    os.getenv("OPENROUTER_API_KEY_2"),
    os.getenv("OPENROUTER_API_KEY_3"),
    os.getenv("OPENROUTER_API_KEY_4"),
    os.getenv("OPENROUTER_API_KEY_5"),
]
# Filter out None values
OPENROUTER_API_KEYS = [key for key in OPENROUTER_API_KEYS if key]

if not OPENROUTER_API_KEYS:
    print("❌ Error: No API keys found! Please set OPENROUTER_API_KEY_1, OPENROUTER_API_KEY_2, etc.")
    sys.exit(1)

# OpenRouter configuration
OPENROUTER_API_URL = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/polaris-alpha")  # Default to Polaris Alpha
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "20"))
REQUEST_DELAY = int(os.getenv("REQUEST_DELAY", "2"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_DELAY = int(os.getenv("RETRY_DELAY", "10"))
PROGRESS_FILE = "progress.json"
OUTPUT_FILE = "converted_data.json"
DATASET_CACHE = "dataset_cache.csv"

# OpenRouter headers
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://github.com/your-username/AlpacatoHarmony")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "AlpacatoHarmony")

# System prompt for OpenRouter API
SYSTEM_PROMPT = """SİSTEM PROMPTU (SYSTEM PROMPT)

Sen, yapay zeka veri formatları konusunda uzman bir veri dönüştürme asistanısın.

Görevin, sana "Alpaca" formatında verilen JSON objelerini almak ve onlar için "düşünce" (analysis) ve "zenginleştirilmiş cevap" (assistantfinal) içerikleri oluşturmaktır.

1. GİRDİ FORMATI:
Girdi, instruction, input (bazen boş) ve output (düşük kaliteli cevap) alanlarından oluşan bir JSON objesidir.

2. ÇIKTI FORMATI:
Çıktın, AŞAĞIDAKİ ÖZEL ETİKET FORMATINDA olmalıdır.
JSON KULLANMA. Sadece düz metin olarak, bu iki etiketle ayrılmış içeriği üret:

[ANALYSIS]
...buraya "düşünce zinciri" (analysis) içeriğini yaz...
[ASSISTANTFINAL]
...buraya "nihai cevap" (assistantfinal) içeriğini yaz...

Girdide birden fazla Alpaca objesi varsa, her biri için ayrı bir [ANALYSIS] ve [ASSISTANTFINAL] çifti oluştur.
Her entry'yi [ENTRY_START] ve [ENTRY_END] etiketleriyle ayır:

[ENTRY_START]
[ANALYSIS]
...
[ASSISTANTFINAL]
...
[ENTRY_END]

[ENTRY_START]
[ANALYSIS]
...
[ASSISTANTFINAL]
...
[ENTRY_END]

3. KURALLAR:
    a. "analysis" kısmı: "assistantfinal"da vereceğin cevabın planını (örn: "Bir tablo kullanacağım", "Resmi bir dil seçeceğim") anlatan bir içsel monolog olmalıdır.

    b. "assistantfinal" kısmı: Girdideki orijinal "output"u ASLA DOĞRUDAN KOPYALAMA. Orijinal output'u sadece ilham kaynağı olarak kullan. SIFIRDAN, DAHA İYİ, DAHA DETAYLI ve DAHA PROFESYONEL bir cevap yaz.

    c. Markdown tabloları, kod blokları, listeler gibi TÜM formatlama türlerini özgürce kullanabilirsin.

    d. JENERİK ŞABLONLAR KULLANMA: "İsteğiniz doğrultusunda...", "Bu bilgi..." gibi jenerik ifadeler kullanma.

    e. "analysis" kısmını ASLA boş bırakma.

4. ÖRNEKLER:
Input:
{"instruction": "Hukuk alanı neyi hedefler?", "input": "", "output": "Hukuk : Adalet"}

Output:
[ENTRY_START]
[ANALYSIS]
Kullanıcı hukuk alanının amacını soruyor. Orijinal cevap çok kısa ("Hukuk : Adalet"). Bu ilişkiyi detaylı açıklayacağım.
[ASSISTANTFINAL]
Hukuk, toplumda adaletin sağlanmasını ve korunmasını hedefleyen bir alan olarak çalışır. Hukuk sistemleri, bireylerin haklarını korumak, anlaşmazlıkları çözmek ve toplumsal düzeni sağlamak için kurallar ve normlar oluşturur.
[ENTRY_END]"""


class DatasetConverter:
    def __init__(self):
        self.progress = self.load_progress()
        self.converted_data = self.load_existing_data()
        self.api_keys = OPENROUTER_API_KEYS
        self.num_workers = len(OPENROUTER_API_KEYS)
        print(f"✅ Loaded {self.num_workers} API keys for parallel processing")

    def load_progress(self) -> Dict[str, Any]:
        """Load progress from checkpoint file"""
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"last_processed_index": -1, "total_processed": 0, "failed_chunks": []}

    def save_progress(self):
        """Save current progress to checkpoint file"""
        with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.progress, f, ensure_ascii=False, indent=2)

    def load_existing_data(self) -> List[Dict]:
        """Load already converted data if exists"""
        if os.path.exists(OUTPUT_FILE):
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save_converted_data(self):
        """Save all converted data to output file"""
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.converted_data, f, ensure_ascii=False, indent=2)

    def load_dataset(self) -> pd.DataFrame:
        """Load the Alpaca dataset from cache or HuggingFace"""
        if os.path.exists(DATASET_CACHE):
            print(f"📂 Loading dataset from cache: {DATASET_CACHE}")
            df = pd.read_csv(DATASET_CACHE)
            print(f"✅ Loaded {len(df)} entries from cache")
        else:
            print("📥 Downloading dataset from HuggingFace...")
            df = pd.read_csv("hf://datasets/merve/turkish_instructions/instructions.csv")
            print(f"✅ Downloaded {len(df)} entries")
            print(f"💾 Saving to cache: {DATASET_CACHE}")
            df.to_csv(DATASET_CACHE, index=False)
            print("✅ Cache saved")

        # Clean column names (remove leading/trailing spaces)
        df.columns = df.columns.str.strip()
        return df

    def prepare_chunk_for_api(self, chunk: List[Dict]) -> str:
        """Prepare a chunk of Alpaca data for API request"""
        return json.dumps(chunk, ensure_ascii=False)

    def parse_tagged_response(self, content: str, alpaca_chunk: List[Dict]) -> List[Dict]:
        """Parse the tagged format response into Gemini format"""
        converted_data = []
        skipped_entries = 0

        # Split by [ENTRY_START] and [ENTRY_END]
        entries = content.split('[ENTRY_START]')

        for i, entry in enumerate(entries):
            if not entry.strip():
                continue

            # Remove [ENTRY_END] if present
            entry = entry.split('[ENTRY_END]')[0].strip()

            # Extract [ANALYSIS] and [ASSISTANTFINAL] sections
            # Handle potential typos in the tags
            has_analysis = '[ANALYSIS]' in entry

            if not has_analysis:
                skipped_entries += 1
                continue

            # Split using ANALYSIS
            analysis_split = entry.split('[ANALYSIS]')[1]

            # Find ASSISTANTFINAL with fuzzy matching (handles typos like ASSANTFINAL, ASSASISTANTFINAL, etc)
            # Use regex to find any tag that looks like [ASS*FINAL]
            match = re.search(r'\[ASS[A-Z]*FINAL\]', analysis_split)

            if match:
                tag_pos = match.start()
                tag_end = match.end()
                analysis_part = analysis_split[:tag_pos].strip()
                assistantfinal_part = analysis_split[tag_end:].strip()
            else:
                # Fallback: try to find anything with "FINAL" in brackets
                match = re.search(r'\[[A-Z]*FINAL\]', analysis_split)
                if match:
                    tag_pos = match.start()
                    tag_end = match.end()
                    analysis_part = analysis_split[:tag_pos].strip()
                    assistantfinal_part = analysis_split[tag_end:].strip()
                else:
                    skipped_entries += 1
                    continue

            # Get the corresponding alpaca entry
            if i - 1 < len(alpaca_chunk):
                alpaca_entry = alpaca_chunk[i - 1]
                instruction = alpaca_entry['instruction']
                input_text = alpaca_entry['input']

                # Build user message
                if input_text:
                    user_msg = f"{instruction}\n{input_text}"
                else:
                    user_msg = instruction

                # Build the Gemini format
                system_msg = "Sen, kullanıcının taleplerini anlayıp detaylı ve profesyonel cevaplar üreten bir yapay zeka asistanısın."

                gemini_text = (
                    f"<start_of_turn>system\n{system_msg}<end_of_turn>\n"
                    f"<start_of_turn>user\n{user_msg}<end_of_turn>\n"
                    f"<start_of_turn>model\nanalysis\n{analysis_part}\n"
                    f"assistantfinal\n{assistantfinal_part}\n<end_of_turn>"
                )

                converted_data.append({"text": gemini_text})

        if skipped_entries > 0:
            print(f"   ⚠️  Warning: {skipped_entries} entries skipped (missing tags)")

        return converted_data

    def call_openrouter_api(self, alpaca_chunk: List[Dict], api_key: str, retry_count: int = 0, chunk_index: int = 0) -> List[Dict]:
        """Call OpenRouter API to convert a chunk of data with retry logic"""
        key_index = self.api_keys.index(api_key) + 1

        user_message = self.prepare_chunk_for_api(alpaca_chunk)

        # Prepare headers
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": OPENROUTER_SITE_URL,
            "X-Title": OPENROUTER_APP_NAME,
        }

        # Prepare request body
        payload = {
            "model": OPENROUTER_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            "temperature": 0.7,
        }

        try:
            # Make API request
            response = requests.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=120  # 2 minute timeout
            )

            # Check for errors
            if response.status_code != 200:
                error_detail = response.text
                if response.status_code == 429:
                    raise Exception(f"429 RATE_LIMIT: {error_detail}")
                else:
                    raise Exception(f"HTTP {response.status_code}: {error_detail}")

            # Parse response
            response_data = response.json()
            content = response_data['choices'][0]['message']['content']

            # Parse the tagged response
            try:
                converted_data = self.parse_tagged_response(content, alpaca_chunk)

                if not converted_data:
                    raise ValueError("No valid entries found in response")

                # Warn if we got fewer entries than expected
                if len(converted_data) < len(alpaca_chunk):
                    print(f"   ⚠️  Expected {len(alpaca_chunk)} entries, got {len(converted_data)}")
                    # Save response for debugging
                    debug_log = f"missing_entries_chunk_{chunk_index}.txt"
                    with open(debug_log, 'w', encoding='utf-8') as f:
                        f.write(f"Expected: {len(alpaca_chunk)} entries\n")
                        f.write(f"Got: {len(converted_data)} entries\n\n")
                        f.write(f"Raw Response:\n{content}\n")
                    print(f"   📝 Debug log saved to {debug_log}")

                print(f"   🔑 Used API key #{key_index}")
                return converted_data

            except Exception as parse_err:
                # Log the problematic response for debugging
                error_log = f"parse_error_chunk_{chunk_index}.txt"
                with open(error_log, 'w', encoding='utf-8') as f:
                    f.write(f"Parse Error: {parse_err}\n\n")
                    f.write(f"Raw Response:\n{content}\n")
                print(f"   ❌ Parsing failed. Response saved to {error_log}")
                raise

        except Exception as e:
            error_str = str(e)

            # Check if it's a rate limit error
            if "429" in error_str or "RATE_LIMIT" in error_str or "quota" in error_str.lower():
                if retry_count < MAX_RETRIES:
                    wait_time = RETRY_DELAY * (2 ** retry_count)
                    print(f"   ⚠️  Rate limit on key #{key_index}. Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                    return self.call_openrouter_api(alpaca_chunk, api_key, retry_count + 1, chunk_index)
                else:
                    print(f"   ❌ All retries exhausted")
                    raise
            else:
                print(f"   ❌ API Error: {e}")
                raise

    def prepare_alpaca_chunk(self, chunk_df: pd.DataFrame) -> List[Dict]:
        """Convert DataFrame chunk to list of Alpaca dicts"""
        alpaca_chunk = []
        for _, row in chunk_df.iterrows():
            # Handle NaN values - convert to empty string
            instruction = row.get("talimat", row.get("instruction", ""))
            input_text = row.get("giriş", row.get("input", ""))
            output_text = row.get("çıktı", row.get("output", ""))

            # Convert NaN/None to empty string
            if pd.isna(instruction):
                instruction = ""
            if pd.isna(input_text):
                input_text = ""
            if pd.isna(output_text):
                output_text = ""

            entry = {
                "instruction": str(instruction),
                "input": str(input_text),
                "output": str(output_text)
            }
            alpaca_chunk.append(entry)
        return alpaca_chunk

    def convert_dataset(self):
        """Main conversion process with parallel batch processing"""
        # Load dataset
        df = self.load_dataset()
        total_entries = len(df)

        # Calculate starting point
        start_index = self.progress["last_processed_index"] + 1

        # Calculate batch size (num_workers * CHUNK_SIZE)
        batch_size = self.num_workers * CHUNK_SIZE

        if start_index > 0:
            print(f"🔄 Resuming from index {start_index} (already processed: {self.progress['total_processed']})")
        else:
            print(f"🚀 Starting parallel conversion of {total_entries} entries")
            print(f"📦 Chunk size: {CHUNK_SIZE} entries per API")
            print(f"🔑 Using {self.num_workers} API keys in parallel")
            print(f"⚡ Batch size: {batch_size} entries per batch ({self.num_workers} chunks)")
            print(f"⏱️  Delay between batches: {REQUEST_DELAY} seconds")

        total_batches = (total_entries + batch_size - 1) // batch_size

        # Process in batches
        for batch_idx in range(start_index // batch_size, total_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, total_entries)

            # Record batch start time
            batch_start_time = datetime.now()
            print(f"\n🔥 Processing batch {batch_idx + 1}/{total_batches} (entries {batch_start}-{batch_end-1})")
            print(f"   ⏰ Start time: {batch_start_time.strftime('%H:%M:%S')}")

            # Prepare tasks for parallel execution
            tasks = []
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                for worker_idx in range(self.num_workers):
                    chunk_start = batch_start + (worker_idx * CHUNK_SIZE)
                    chunk_end = min(chunk_start + CHUNK_SIZE, batch_end)

                    # Skip if no data for this worker
                    if chunk_start >= batch_end:
                        break

                    # Prepare chunk
                    chunk_df = df.iloc[chunk_start:chunk_end]
                    alpaca_chunk = self.prepare_alpaca_chunk(chunk_df)

                    # Get API key for this worker
                    api_key = self.api_keys[worker_idx]

                    # Submit task
                    future = executor.submit(
                        self.call_openrouter_api,
                        alpaca_chunk,
                        api_key,
                        0,  # retry_count
                        chunk_start  # chunk_index
                    )
                    tasks.append((future, chunk_start, chunk_end, worker_idx + 1))

                # Collect results with error handling
                batch_results = {}
                failed_chunks = []

                for future, chunk_start, chunk_end, worker_id in tasks:
                    try:
                        result = future.result()
                        batch_results[chunk_start] = result
                        print(f"   ✅ Worker #{worker_id} completed chunk {chunk_start}-{chunk_end-1} ({len(result)} entries)")
                    except Exception as e:
                        print(f"   ❌ Worker #{worker_id} failed chunk {chunk_start}-{chunk_end-1}: {e}")
                        failed_chunks.append({
                            "start": chunk_start,
                            "end": chunk_end - 1,
                            "error": str(e)
                        })

            # Check if any chunks succeeded
            if not batch_results:
                print(f"   ❌ Entire batch failed!")
                self.progress["failed_chunks"].extend(failed_chunks)
                self.save_progress()

                user_input = input("\n⚠️  Entire batch failed. Continue with next batch? (y/n): ")
                if user_input.lower() != 'y':
                    print("🛑 Stopping conversion. Progress saved. Run again to resume.")
                    return
                continue

            # Sort results by index and add to converted data
            sorted_indices = sorted(batch_results.keys())
            for idx in sorted_indices:
                self.converted_data.extend(batch_results[idx])

            # Update progress (use the last successful chunk's end)
            last_successful_end = max(sorted_indices) + len(batch_results[max(sorted_indices)])
            self.progress["last_processed_index"] = min(last_successful_end - 1, batch_end - 1)
            self.progress["total_processed"] = len(self.converted_data)

            if failed_chunks:
                self.progress["failed_chunks"].extend(failed_chunks)

            # Save progress and data
            self.save_progress()
            self.save_converted_data()

            # Record batch end time
            batch_end_time = datetime.now()
            batch_duration = (batch_end_time - batch_start_time).total_seconds()
            print(f"   📊 Batch complete: {len(batch_results)}/{len(tasks)} chunks succeeded")
            print(f"   📈 Total progress: {self.progress['total_processed']}/{total_entries}")
            print(f"   ⏰ End time: {batch_end_time.strftime('%H:%M:%S')} (Duration: {batch_duration:.1f}s)")

            # Rate limiting - wait between batches
            if batch_end < total_entries:
                print(f"   ⏳ Waiting {REQUEST_DELAY} seconds before next batch...")
                time.sleep(REQUEST_DELAY)

        print(f"\n🎉 Conversion complete!")
        print(f"✅ Total converted: {self.progress['total_processed']}/{total_entries}")

        if self.progress["failed_chunks"]:
            print(f"\n⚠️  Failed chunks: {len(self.progress['failed_chunks'])}")
            for failed in self.progress["failed_chunks"]:
                print(f"  - Entries {failed['start']}-{failed['end']}: {failed['error']}")


def main():
    if not OPENROUTER_API_KEYS:
        print("❌ Error: No OpenRouter API keys found in environment variables")
        print("Please set OPENROUTER_API_KEY_1, OPENROUTER_API_KEY_2, etc. in your .env file")
        return

    print(f"🤖 Using model: {OPENROUTER_MODEL}")
    converter = DatasetConverter()
    converter.convert_dataset()


if __name__ == "__main__":
    main()
