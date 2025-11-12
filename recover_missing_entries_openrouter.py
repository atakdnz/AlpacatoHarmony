import os
import sys
import json
import pandas as pd
import requests
from dotenv import load_dotenv
from typing import List, Dict, Set, Tuple
import time
import re
from datetime import datetime

# Fix Windows console encoding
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
OPENROUTER_API_KEYS = [key for key in OPENROUTER_API_KEYS if key]

OPENROUTER_API_URL = os.getenv("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/polaris-alpha")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "https://github.com/your-username/AlpacatoHarmony")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "AlpacatoHarmony")

DATASET_CACHE = "dataset_cache.csv"
CONVERTED_DATA_FILE = "converted_data.json"
RECOVERED_DATA_FILE = "converted_data_failed.json"  # Where failed chunk recoveries are saved
RECOVERY_PROGRESS_FILE = "failed_chunks_progress.json"  # Progress tracking for failed chunks
RECOVERY_CHUNK_SIZE = 20  # Process 20 entries per API call (same as main script)
REQUEST_DELAY = 2
MAX_RETRIES = 3
RETRY_DELAY = 10

# System prompt (same as main script)
SYSTEM_PROMPT = """SİSTEM PROMPTU (SYSTEM PROMPT)

Sen, yapay zeka veri formatları konusunda uzman bir veri dönüştürme asistanısın.

Görevin, sana "Alpaca" formatında verilen JSON objelerini almak ve onlar için "düşünce" (analysis) ve "zenginleştirilmiş cevap" (assistantfinal) içerikleri oluşturmaktır.

1. GİRDİ FORMATI:
Girdi, instruction, input (bazen boş) ve output (düşük kaliteli cevap) alanlarından oluşan bir JSON objesidir.

2. ÇIKTI FORMATI:
Çıktın, AŞAĞIDAKİ ÖZEL ETİKET FORMATINDA olmalıdır.
JSON KULLANMA. Sadece düz metin olarak, bu iki etiketle ayrılmış içeriği üret:

[ENTRY_START]
[ANALYSIS]
...buraya "düşünce zinciri" (analysis) içeriğini yaz...
[ASSISTANTFINAL]
...buraya "nihai cevap" (assistantfinal) içeriğini yaz...
[ENTRY_END]

Girdide birden fazla Alpaca objesi varsa, her biri için ayrı bir [ANALYSIS] ve [ASSISTANTFINAL] çifti oluştur.
Her entry'yi [ENTRY_START] ve [ENTRY_END] etiketleriyle ayır.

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


class MissingEntryRecovery:
    def __init__(self):
        self.api_keys = OPENROUTER_API_KEYS
        self.current_api_index = 0
        self.recovery_progress = self.load_recovery_progress()
        print(f"✅ Loaded {len(self.api_keys)} API keys")

    def load_recovery_progress(self) -> Dict:
        """Load recovery progress from checkpoint file (failed_chunks_progress.json)"""
        if os.path.exists(RECOVERY_PROGRESS_FILE):
            with open(RECOVERY_PROGRESS_FILE, 'r', encoding='utf-8') as f:
                progress = json.load(f)
                processed_chunks = progress.get('processed_chunk_indices', [])
                total_processed = progress.get('total_processed', 0)
                print(f"📂 Loaded recovery progress: {len(processed_chunks)} chunks processed, {total_processed} entries recovered")
                return progress
        return {"processed_chunk_indices": [], "total_processed": 0, "still_failed_chunks": []}

    def save_recovery_progress(self, processed_chunk_indices: List[int], total_processed: int, still_failed_chunks: List[Dict]):
        """Save recovery progress to checkpoint file (failed_chunks_progress.json)"""
        progress = {
            "processed_chunk_indices": processed_chunk_indices,
            "total_processed": total_processed,
            "still_failed_chunks": still_failed_chunks
        }
        with open(RECOVERY_PROGRESS_FILE, 'w', encoding='utf-8') as f:
            json.dump(progress, f, ensure_ascii=False, indent=2)

    def get_next_api_key(self) -> str:
        """Round-robin API key selection"""
        key = self.api_keys[self.current_api_index]
        self.current_api_index = (self.current_api_index + 1) % len(self.api_keys)
        return key

    def load_dataset(self) -> pd.DataFrame:
        """Load dataset from cache"""
        if not os.path.exists(DATASET_CACHE):
            print(f"❌ Dataset cache not found: {DATASET_CACHE}")
            sys.exit(1)

        print(f"📂 Loading dataset from cache: {DATASET_CACHE}")
        df = pd.read_csv(DATASET_CACHE)
        df.columns = df.columns.str.strip()
        print(f"✅ Loaded {len(df)} entries from cache")
        return df

    def find_missing_indices(self, df: pd.DataFrame) -> Tuple[Set[int], List[Dict]]:
        """Find missing entry indices by comparing dataset with converted data"""
        total_entries = len(df)
        all_indices = set(range(total_entries))

        if not os.path.exists(CONVERTED_DATA_FILE):
            print(f"❌ Converted data file not found: {CONVERTED_DATA_FILE}")
            return all_indices

        print(f"📊 Analyzing converted data...")

        # Load converted data and extract processed indices
        # We'll track which original indices were processed
        # Since we don't have explicit index tracking, we'll count entries
        with open(CONVERTED_DATA_FILE, 'r', encoding='utf-8') as f:
            converted_data = json.load(f)

        processed_count = len(converted_data)
        print(f"✅ Found {processed_count} converted entries")

        # Since we process sequentially, missing entries are gaps in the sequence
        # We need to be smarter - check progress.json
        if os.path.exists("progress.json"):
            with open("progress.json", 'r', encoding='utf-8') as f:
                progress = json.load(f)

            last_processed = progress.get("last_processed_index", -1)
            total_processed = progress.get("total_processed", 0)

            print(f"📈 Progress info:")
            print(f"   Last processed index: {last_processed}")
            print(f"   Total processed: {total_processed}")

            # Calculate missing entries
            expected_count = last_processed + 1
            missing_count = expected_count - total_processed

            print(f"⚠️  Expected: {expected_count} entries")
            print(f"⚠️  Got: {total_processed} entries")
            print(f"⚠️  Missing: {missing_count} entries (~{missing_count/expected_count*100:.2f}%)")

            # Since we can't track exact indices, we'll need to re-process failed chunks
            failed_chunks = progress.get("failed_chunks", [])

            if failed_chunks:
                print(f"\n❌ Found {len(failed_chunks)} explicitly failed chunks")

            # Return indices from failed chunks and the failed chunk info
            missing_indices = set()
            for chunk in failed_chunks:
                start = chunk['start']
                end = chunk['end']
                missing_indices.update(range(start, end + 1))

            # If no failed chunks but we have missing entries, we need manual approach
            if not missing_indices and missing_count > 0:
                print(f"\n⚠️  No explicit failed chunks found, but {missing_count} entries are missing.")
                print(f"💡 This suggests entries were skipped during processing (typo issues).")
                print(f"🔍 Estimating missing indices based on success rate...")

                # We can't determine exact indices without tracking, so inform user
                print(f"\n❌ Cannot automatically determine missing entry indices.")
                print(f"📝 Recommendation: Run full validation after main script completes.")
                return set(), []

            return missing_indices, failed_chunks

        print(f"⚠️  No progress.json found, cannot determine missing entries accurately")
        return set(), []

    def OLD_parse_tagged_response_UNUSED(self, content: str, alpaca_entry: Dict, original_index: int) -> Dict:
        """Parse single entry tagged response"""
        # Find ANALYSIS and ASSISTANTFINAL with fuzzy matching
        if '[ANALYSIS]' not in content:
            raise ValueError("Missing [ANALYSIS] tag")

        analysis_split = content.split('[ANALYSIS]')[1]

        # Fuzzy match for ASSISTANTFINAL
        match = re.search(r'\[ASS[A-Z]*FINAL\]', analysis_split)

        if match:
            tag_pos = match.start()
            tag_end = match.end()
            analysis_part = analysis_split[:tag_pos].strip()
            assistantfinal_part = analysis_split[tag_end:].strip()
        else:
            # Fallback: find anything with FINAL
            match = re.search(r'\[[A-Z]*FINAL\]', analysis_split)
            if match:
                tag_pos = match.start()
                tag_end = match.end()
                analysis_part = analysis_split[:tag_pos].strip()
                assistantfinal_part = analysis_split[tag_end:].strip()
            else:
                raise ValueError("Missing [ASSISTANTFINAL] tag")

        # Build Gemini format
        instruction = alpaca_entry['instruction']
        input_text = alpaca_entry['input']

        if input_text:
            user_msg = f"{instruction}\n{input_text}"
        else:
            user_msg = instruction

        system_msg = "Sen, kullanıcının taleplerini anlayıp detaylı ve profesyonel cevaplar üreten bir yapay zeka asistanısın."

        gemini_text = (
            f"<start_of_turn>system\n{system_msg}<end_of_turn>\n"
            f"<start_of_turn>user\n{user_msg}<end_of_turn>\n"
            f"<start_of_turn>model\nanalysis\n{analysis_part}\n"
            f"assistantfinal\n{assistantfinal_part}\n<end_of_turn>"
        )

        return {
            "text": gemini_text,
            "original_index": original_index
        }

    def process_chunk(self, alpaca_chunk: List[Dict], chunk_start_idx: int, retry_count: int = 0) -> List[Dict]:
        """Process a chunk of missing entries (20 entries per API call)"""
        api_key = self.get_next_api_key()
        key_index = self.api_keys.index(api_key) + 1

        user_message = json.dumps(alpaca_chunk, ensure_ascii=False)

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
                timeout=120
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

            # Parse the tagged response for multiple entries
            converted_data = self.parse_tagged_response(content, alpaca_chunk)

            if not converted_data:
                raise ValueError("No valid entries found in response")

            if len(converted_data) < len(alpaca_chunk):
                print(f"   ⚠️  Expected {len(alpaca_chunk)} entries, got {len(converted_data)}")

            print(f"   ✅ Recovered {len(converted_data)} entries (API key #{key_index})")
            return converted_data

        except Exception as e:
            error_str = str(e)

            # Retry on rate limit
            if "429" in error_str or "RATE_LIMIT" in error_str or "quota" in error_str.lower():
                if retry_count < MAX_RETRIES:
                    wait_time = RETRY_DELAY * (2 ** retry_count)
                    print(f"   ⚠️  Rate limit on key #{key_index}. Retrying after {wait_time}s...")
                    time.sleep(wait_time)
                    return self.process_chunk(alpaca_chunk, chunk_start_idx, retry_count + 1)

            print(f"   ❌ API Error: {e}")
            raise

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

    def recover_missing_entries(self):
        """Main recovery process"""
        print(f"\n{'='*60}")
        print(f"🔍 MISSING ENTRY RECOVERY (OpenRouter)")
        print(f"{'='*60}\n")

        # Load dataset
        df = self.load_dataset()

        # Find missing indices and failed chunks
        missing_indices, failed_chunk_list = self.find_missing_indices(df)

        if not missing_indices:
            print(f"\n✅ No missing entries found! All entries processed successfully.")
            return

        print(f"\n🎯 Found {len(missing_indices)} missing entries to recover")
        print(f"📝 Missing indices: {sorted(list(missing_indices))[:20]}{'...' if len(missing_indices) > 20 else ''}")

        # Load existing recovered data if resuming
        if os.path.exists(RECOVERED_DATA_FILE):
            with open(RECOVERED_DATA_FILE, 'r', encoding='utf-8') as f:
                recovered_data = json.load(f)
            print(f"\n🔄 Found existing recovered data: {len(recovered_data)} entries")
        else:
            recovered_data = []

        # Get already processed chunk indices from failed_chunks_progress.json
        processed_chunk_indices = self.recovery_progress.get("processed_chunk_indices", [])
        total_processed = self.recovery_progress.get("total_processed", 0)
        still_failed_chunks = self.recovery_progress.get("still_failed_chunks", [])

        # Convert chunk indices to entry indices
        already_processed_entries = set()
        for chunk_idx in processed_chunk_indices:
            if chunk_idx < len(failed_chunk_list):
                chunk = failed_chunk_list[chunk_idx]
                already_processed_entries.update(range(chunk['start'], chunk['end'] + 1))

        # Filter out already processed indices
        remaining_indices = missing_indices - already_processed_entries

        if already_processed_entries:
            print(f"\n📊 Already processed: {len(already_processed_entries)} entries from {len(processed_chunk_indices)} chunks")
            print(f"   ✅ Total recovered so far: {total_processed} entries")

        if not remaining_indices:
            print(f"\n✅ All missing entries already processed!")
            print(f"   Total recovered: {total_processed}/{len(missing_indices)}")
            return

        print(f"\n🎯 Remaining to recover: {len(remaining_indices)} entries")
        print(f"   Progress: {len(already_processed_entries)}/{len(missing_indices)} ({len(already_processed_entries)/len(missing_indices)*100:.1f}%)")

        # Confirm with user
        user_input = input(f"\n⚠️  Recover {len(remaining_indices)} remaining entries? (y/n): ")
        if user_input.lower() != 'y':
            print("🛑 Recovery cancelled.")
            return

        # Track which chunks we're currently processing
        current_chunk_idx = None
        current_chunk_entries = []
        chunk_to_idx_map = {}

        # Create a map from entry index to chunk index
        for chunk_idx, chunk in enumerate(failed_chunk_list):
            for entry_idx in range(chunk['start'], chunk['end'] + 1):
                chunk_to_idx_map[entry_idx] = chunk_idx

        # Process in chunks of 20 entries (like the main script)
        remaining_indices_list = sorted(remaining_indices)
        total_chunks = (len(remaining_indices_list) + RECOVERY_CHUNK_SIZE - 1) // RECOVERY_CHUNK_SIZE

        for chunk_num in range(total_chunks):
            chunk_start_pos = chunk_num * RECOVERY_CHUNK_SIZE
            chunk_end_pos = min(chunk_start_pos + RECOVERY_CHUNK_SIZE, len(remaining_indices_list))
            chunk_indices = remaining_indices_list[chunk_start_pos:chunk_end_pos]

            # Record chunk start time
            chunk_start_time = datetime.now()
            print(f"\n📤 Processing chunk {chunk_num + 1}/{total_chunks} (entries {chunk_indices[0]}-{chunk_indices[-1]}, {len(chunk_indices)} entries)")
            print(f"   ⏰ Start time: {chunk_start_time.strftime('%H:%M:%S')}")

            # Prepare alpaca chunk
            alpaca_chunk = []
            for original_index in chunk_indices:
                row = df.iloc[original_index]

                instruction = row.get("talimat", row.get("instruction", ""))
                input_text = row.get("giriş", row.get("input", ""))
                output_text = row.get("çıktı", row.get("output", ""))

                # Handle NaN
                if pd.isna(instruction):
                    instruction = ""
                if pd.isna(input_text):
                    input_text = ""
                if pd.isna(output_text):
                    output_text = ""

                alpaca_entry = {
                    "instruction": str(instruction),
                    "input": str(input_text),
                    "output": str(output_text)
                }
                alpaca_chunk.append(alpaca_entry)

            try:
                # Process entire chunk in one API call
                results = self.process_chunk(alpaca_chunk, chunk_indices[0])

                # Add results to recovered data
                recovered_data.extend(results)
                total_processed += len(results)

                # Track which original chunk these entries belong to
                for original_index in chunk_indices:
                    if original_index in chunk_to_idx_map:
                        chunk_idx = chunk_to_idx_map[original_index]
                        if chunk_idx not in processed_chunk_indices:
                            processed_chunk_indices.append(chunk_idx)

                # Record chunk end time
                chunk_end_time = datetime.now()
                chunk_duration = (chunk_end_time - chunk_start_time).total_seconds()
                print(f"   ⏰ End time: {chunk_end_time.strftime('%H:%M:%S')} (Duration: {chunk_duration:.1f}s)")

                # Save progress after each successful chunk
                self.save_recovery_progress(processed_chunk_indices, total_processed, still_failed_chunks)

                # Save recovered data incrementally
                with open(RECOVERED_DATA_FILE, 'w', encoding='utf-8') as f:
                    json.dump(recovered_data, f, ensure_ascii=False, indent=2)

                # Delay between chunks
                if chunk_num < total_chunks - 1:
                    time.sleep(REQUEST_DELAY)

            except Exception as e:
                chunk_end_time = datetime.now()
                chunk_duration = (chunk_end_time - chunk_start_time).total_seconds()
                print(f"   ❌ Failed to recover chunk")
                print(f"   ⏰ End time: {chunk_end_time.strftime('%H:%M:%S')} (Duration: {chunk_duration:.1f}s)")

                # Save progress after each failure too
                self.save_recovery_progress(processed_chunk_indices, total_processed, still_failed_chunks)

        # Final save of recovered data
        if recovered_data:
            print(f"\n💾 Final save: {len(recovered_data)} recovered entries to {RECOVERED_DATA_FILE}")
            with open(RECOVERED_DATA_FILE, 'w', encoding='utf-8') as f:
                json.dump(recovered_data, f, ensure_ascii=False, indent=2)
            print(f"✅ Recovered entries saved!")

            # Optionally merge with main file
            merge_input = input(f"\n🔀 Merge recovered entries into {CONVERTED_DATA_FILE}? (y/n): ")
            if merge_input.lower() == 'y':
                with open(CONVERTED_DATA_FILE, 'r', encoding='utf-8') as f:
                    main_data = json.load(f)

                # Remove original_index before merging
                for entry in recovered_data:
                    entry.pop('original_index', None)

                main_data.extend(recovered_data)

                with open(CONVERTED_DATA_FILE, 'w', encoding='utf-8') as f:
                    json.dump(main_data, f, ensure_ascii=False, indent=2)

                print(f"✅ Merged! Total entries: {len(main_data)}")

        # Summary
        print(f"\n{'='*60}")
        print(f"📊 RECOVERY SUMMARY")
        print(f"{'='*60}")
        print(f"✅ Total recovered: {total_processed}/{len(missing_indices)}")
        print(f"   - Chunks processed: {len(processed_chunk_indices)}/{len(failed_chunk_list)}")
        print(f"   - This session: {len(remaining_indices)} entries attempted")
        if still_failed_chunks:
            print(f"❌ Still failed chunks: {len(still_failed_chunks)}")
        print(f"{'='*60}\n")


def main():
    if not OPENROUTER_API_KEYS:
        print("❌ Error: No OpenRouter API keys found in environment variables")
        print("Please set OPENROUTER_API_KEY_1, OPENROUTER_API_KEY_2, etc. in your .env file")
        return

    print(f"🤖 Using model: {OPENROUTER_MODEL}")
    recovery = MissingEntryRecovery()
    recovery.recover_missing_entries()


if __name__ == "__main__":
    main()
