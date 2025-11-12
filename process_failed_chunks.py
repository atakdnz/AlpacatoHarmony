import os
import sys
import json
import time
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

# Configuration
GEMINI_API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3"),
    os.getenv("GEMINI_API_KEY_4"),
    os.getenv("GEMINI_API_KEY_5"),
]
# Filter out None values
GEMINI_API_KEYS = [key for key in GEMINI_API_KEYS if key]

if not GEMINI_API_KEYS:
    print("❌ Error: No API keys found! Please set GEMINI_API_KEY_1, GEMINI_API_KEY_2, etc.")
    sys.exit(1)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "20"))
REQUEST_DELAY = int(os.getenv("REQUEST_DELAY", "2"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_DELAY = int(os.getenv("RETRY_DELAY", "10"))
PROGRESS_FILE = "progress.json"
FAILED_OUTPUT_FILE = "converted_data_failed.json"  # Separate file for failed chunks
DATASET_CACHE = "dataset_cache.csv"
FAILED_PROGRESS_FILE = "failed_chunks_progress.json"

# System prompt (same as main script)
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


class FailedChunkProcessor:
    def __init__(self):
        self.main_progress = self.load_main_progress()
        self.failed_progress = self.load_failed_progress()
        self.converted_data = self.load_existing_failed_data()
        self.api_keys = GEMINI_API_KEYS
        self.num_workers = len(GEMINI_API_KEYS)
        print(f"✅ Loaded {self.num_workers} API keys for parallel processing")

    def load_main_progress(self) -> Dict[str, Any]:
        """Load main progress file to get failed chunks"""
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"last_processed_index": -1, "total_processed": 0, "failed_chunks": []}

    def load_failed_progress(self) -> Dict[str, Any]:
        """Load progress of failed chunk processing"""
        if os.path.exists(FAILED_PROGRESS_FILE):
            with open(FAILED_PROGRESS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"processed_chunk_indices": [], "total_processed": 0, "still_failed_chunks": []}

    def save_failed_progress(self):
        """Save failed chunk processing progress"""
        with open(FAILED_PROGRESS_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.failed_progress, f, ensure_ascii=False, indent=2)

    def load_existing_failed_data(self) -> List[Dict]:
        """Load already converted failed chunk data"""
        if os.path.exists(FAILED_OUTPUT_FILE):
            with open(FAILED_OUTPUT_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []

    def save_failed_data(self):
        """Save converted failed chunk data to separate file"""
        with open(FAILED_OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.converted_data, f, ensure_ascii=False, indent=2)

    def load_dataset(self) -> pd.DataFrame:
        """Load the Alpaca dataset from cache"""
        if os.path.exists(DATASET_CACHE):
            print(f"📂 Loading dataset from cache: {DATASET_CACHE}")
            df = pd.read_csv(DATASET_CACHE)
            print(f"✅ Loaded {len(df)} entries from cache")
        else:
            print("❌ Error: Dataset cache not found! Run main script first.")
            sys.exit(1)

        # Clean column names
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
            has_analysis = '[ANALYSIS]' in entry

            if not has_analysis:
                skipped_entries += 1
                continue

            # Split using ANALYSIS
            analysis_split = entry.split('[ANALYSIS]')[1]

            # Find ASSISTANTFINAL with fuzzy matching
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

    def call_gemini_api(self, alpaca_chunk: List[Dict], api_key: str, retry_count: int = 0, chunk_index: int = 0) -> List[Dict]:
        """Call Gemini API to convert a chunk of data with retry logic"""
        key_index = self.api_keys.index(api_key) + 1

        # Configure Gemini with current API key
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(GEMINI_MODEL)

        user_message = self.prepare_chunk_for_api(alpaca_chunk)

        try:
            # Generate content
            response = model.generate_content(
                f"{SYSTEM_PROMPT}\n\n{user_message}",
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                )
            )

            content = response.text

            # Parse the tagged response
            try:
                converted_data = self.parse_tagged_response(content, alpaca_chunk)

                if not converted_data:
                    raise ValueError("No valid entries found in response")

                if len(converted_data) < len(alpaca_chunk):
                    print(f"   ⚠️  Expected {len(alpaca_chunk)} entries, got {len(converted_data)}")
                    debug_log = f"failed_retry_chunk_{chunk_index}.txt"
                    with open(debug_log, 'w', encoding='utf-8') as f:
                        f.write(f"Expected: {len(alpaca_chunk)} entries\n")
                        f.write(f"Got: {len(converted_data)} entries\n\n")
                        f.write(f"Raw Response:\n{content}\n")
                    print(f"   📝 Debug log saved to {debug_log}")

                print(f"   🔑 Used API key #{key_index}")
                return converted_data

            except Exception as parse_err:
                error_log = f"failed_retry_parse_error_{chunk_index}.txt"
                with open(error_log, 'w', encoding='utf-8') as f:
                    f.write(f"Parse Error: {parse_err}\n\n")
                    f.write(f"Raw Response:\n{content}\n")
                print(f"   ❌ Parsing failed. Response saved to {error_log}")
                raise

        except Exception as e:
            error_str = str(e)

            # Check if it's a rate limit error
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "quota" in error_str.lower():
                if retry_count < MAX_RETRIES:
                    wait_time = RETRY_DELAY * (2 ** retry_count)
                    print(f"   ⚠️  Rate limit on key #{key_index}. Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                    return self.call_gemini_api(alpaca_chunk, api_key, retry_count + 1, chunk_index)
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
            # Handle NaN values
            instruction = row.get("talimat", row.get("instruction", ""))
            input_text = row.get("giriş", row.get("input", ""))
            output_text = row.get("çıktı", row.get("output", ""))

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

    def process_failed_chunks(self):
        """Process all failed chunks from main progress file"""
        # Load dataset
        df = self.load_dataset()

        # Get failed chunks that haven't been processed yet
        failed_chunks = self.main_progress.get("failed_chunks", [])
        processed_indices = set(self.failed_progress.get("processed_chunk_indices", []))

        # Filter out already processed chunks
        remaining_failed_chunks = [
            chunk for i, chunk in enumerate(failed_chunks)
            if i not in processed_indices
        ]

        if not remaining_failed_chunks:
            print("✅ No failed chunks to process!")
            return

        total_failed = len(failed_chunks)
        remaining = len(remaining_failed_chunks)

        print(f"🔍 Found {total_failed} failed chunks in progress.json")
        print(f"📦 Already processed: {len(processed_indices)}")
        print(f"🔄 Remaining to process: {remaining}")

        # Process failed chunks in parallel batches
        batch_size = self.num_workers
        total_batches = (remaining + batch_size - 1) // batch_size

        for batch_idx in range(total_batches):
            batch_start = batch_idx * batch_size
            batch_end = min(batch_start + batch_size, remaining)

            print(f"\n🔥 Processing batch {batch_idx + 1}/{total_batches}")

            # Prepare tasks for parallel execution
            tasks = []
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                for worker_idx in range(batch_size):
                    chunk_list_idx = batch_start + worker_idx

                    if chunk_list_idx >= len(remaining_failed_chunks):
                        break

                    failed_chunk = remaining_failed_chunks[chunk_list_idx]
                    chunk_start = failed_chunk["start"]
                    chunk_end = failed_chunk["end"]

                    # Get original index in failed_chunks list
                    original_idx = failed_chunks.index(failed_chunk)

                    print(f"   🔄 Retrying chunk {chunk_start}-{chunk_end} (original error: {failed_chunk['error'][:100]}...)")

                    # Prepare chunk from dataset
                    # Note: chunk_end is already inclusive in failed_chunks
                    chunk_df = df.iloc[chunk_start:chunk_end + 1]
                    alpaca_chunk = self.prepare_alpaca_chunk(chunk_df)

                    # Get API key for this worker
                    api_key = self.api_keys[worker_idx % self.num_workers]

                    # Submit task
                    future = executor.submit(
                        self.call_gemini_api,
                        alpaca_chunk,
                        api_key,
                        0,
                        chunk_start
                    )
                    tasks.append((future, chunk_start, chunk_end, worker_idx + 1, original_idx))

                # Collect results
                batch_successes = 0
                still_failed = []

                for future, chunk_start, chunk_end, worker_id, original_idx in tasks:
                    try:
                        result = future.result()
                        self.converted_data.extend(result)
                        self.failed_progress["processed_chunk_indices"].append(original_idx)
                        batch_successes += 1
                        print(f"   ✅ Worker #{worker_id} succeeded: chunk {chunk_start}-{chunk_end} ({len(result)} entries)")
                    except Exception as e:
                        print(f"   ❌ Worker #{worker_id} still failed: chunk {chunk_start}-{chunk_end}: {e}")
                        still_failed.append({
                            "start": chunk_start,
                            "end": chunk_end,
                            "error": str(e)
                        })

            # Update progress
            self.failed_progress["total_processed"] = len(self.converted_data)
            if still_failed:
                self.failed_progress["still_failed_chunks"].extend(still_failed)

            # Save progress and data after each batch
            self.save_failed_progress()
            self.save_failed_data()

            print(f"   📊 Batch complete: {batch_successes}/{len(tasks)} chunks succeeded")
            print(f"   📈 Total recovered: {self.failed_progress['total_processed']} entries")

            # Rate limiting
            if batch_end < remaining:
                print(f"   ⏳ Waiting {REQUEST_DELAY} seconds before next batch...")
                time.sleep(REQUEST_DELAY)

        print(f"\n{'='*60}")
        print(f"🎉 FAILED CHUNK PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"✅ Total recovered entries: {self.failed_progress['total_processed']}")
        print(f"📁 Saved to: {FAILED_OUTPUT_FILE}")
        print(f"📊 Processed chunks: {len(self.failed_progress['processed_chunk_indices'])}/{len(failed_chunks)}")

        success_rate = (len(self.failed_progress['processed_chunk_indices']) / len(failed_chunks) * 100) if failed_chunks else 0
        print(f"📈 Success rate: {success_rate:.2f}%")

        if self.failed_progress["still_failed_chunks"]:
            print(f"\n⚠️  Still failed chunks: {len(self.failed_progress['still_failed_chunks'])}")
            for failed in self.failed_progress["still_failed_chunks"][:10]:
                print(f"  - Entries {failed['start']}-{failed['end']}: {failed['error'][:100]}")
            if len(self.failed_progress["still_failed_chunks"]) > 10:
                print(f"  ... and {len(self.failed_progress['still_failed_chunks']) - 10} more")

        print(f"\n💡 Next steps:")
        print(f"  1. Check {FAILED_OUTPUT_FILE} for recovered data")
        print(f"  2. Combine with main file when ready: merge_datasets.py")
        print(f"  3. Re-run this script to retry still-failed chunks")
        print(f"{'='*60}\n")


def main():
    if not GEMINI_API_KEYS:
        print("❌ Error: No Gemini API keys found in environment variables")
        return

    print(f"🤖 Using model: {GEMINI_MODEL}")
    print(f"🔑 Using {len(GEMINI_API_KEYS)} API keys\n")

    processor = FailedChunkProcessor()
    processor.process_failed_chunks()


if __name__ == "__main__":
    main()
