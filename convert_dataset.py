import os
import sys
import json
import time
import pandas as pd
import requests
from dotenv import load_dotenv
from typing import List, Dict, Any

# Fix Windows console encoding for emojis
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

# Configuration
GLM_API_KEY = os.getenv("GLM_API_KEY")
GLM_API_URL = os.getenv("GLM_API_URL", "https://api.z.ai/api/paas/v4/chat/completions")
GLM_MODEL = os.getenv("GLM_MODEL", "glm-4.6")
CHUNK_SIZE = 10
REQUEST_DELAY = int(os.getenv("REQUEST_DELAY", "3"))  # Delay in seconds between API calls
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "5"))  # Max retries for rate limit errors
RETRY_DELAY = int(os.getenv("RETRY_DELAY", "10"))  # Initial delay for retries (exponential backoff)
PROGRESS_FILE = "progress.json"
OUTPUT_FILE = "converted_data.json"
DATASET_CACHE = "dataset_cache.csv"

# System prompt for GLM API
SYSTEM_PROMPT = """SİSTEM PROMPTU (SYSTEM PROMPT)

Sen, yapay zeka veri formatları konusunda uzman bir veri dönüştürme asistanısın.

Görevin, sana "Alpaca" formatında verilen JSON objelerini "OpenAI Harmony" (gpt-oss) formatına dönüştürmektir.

1. Alpaca Formatı (Girdi)

Girdi, instruction, input (bazen boş) ve output alanlarından oluşan bir JSON objesidir.
JSON

{
  "instruction": "Kullanıcının talimatı burada yer alır.",
  "input": "Talimat için ek bağlam (eğer varsa).",
  "output": "Alpaca modelinin verdiği cevap."
}

2. Harmony Formatı (Çıktı)

Çıktı, messages listesi içeren ve analysis ile final kanallarını kullanan bir JSON objesi olmalıdır.
JSON

{
  "messages": [
    {
      "role": "user",
      "content": "Kullanıcının birleştirilmiş talimatı."
    },
    {
      "role": "assistant",
      "content": [
        {
          "type": "channel",
          "name": "analysis",
          "content": "Cevaba nasıl ulaşıldığına dair İÇSEL DÜŞÜNCE ZİNCİRİ (Senin üreteceğin)."
        },
        {
          "type": "channel",
          "name": "final",
          "content": "Kullanıcıya gösterilen nihai cevap."
        }
      ]
    }
  ]
}

3. Dönüşüm Kuralları

    user Rolü: Alpaca'daki instruction ve input alanlarını mantıklı bir şekilde birleştirerek user rolünün content alanını oluştur. Eğer input alanı boşsa, sadece instruction alanını kullan.

    final Kanalı: Alpaca'daki output alanını DEĞİŞTİRMEDEN DOĞRUDAN final kanalının content alanına kopyala.

    analysis Kanalı: EN ÖNEMLİ KURAL: final kanalındaki cevaba ulaşmak için bir modelin izleyebileceği mantıklı, kısa bir "düşünce zinciri" (Chain-of-Thought) SEN OLUŞTURMALISIN. Bu, "Kullanıcı X istedi. Önce Y'yi analiz edeceğim. Sonra Z'yi formüle edip cevap vereceğim." gibi bir içsel monolog olmalıdır. Bu, final kanalındaki cevabı haklı çıkarmalıdır.

4. Çıktı Talimatları

    Sadece ve sadece JSON formatında cevap ver. Yorum, giriş veya çıkış cümlesi ekleme.

    Girdideki her bir Alpaca objesi için bir Harmony objesi oluştur ve bunları bir JSON listesi (array) içinde sun.

    analysis kanalını ASLA boş bırakma."""


class DatasetConverter:
    def __init__(self):
        self.progress = self.load_progress()
        self.converted_data = self.load_existing_data()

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
        return df

    def prepare_chunk_for_api(self, chunk: List[Dict]) -> str:
        """Prepare a chunk of Alpaca data for API request"""
        return json.dumps(chunk, ensure_ascii=False)

    def call_glm_api(self, alpaca_chunk: List[Dict], retry_count: int = 0) -> List[Dict]:
        """Call GLM API to convert a chunk of data with retry logic"""
        headers = {
            "Authorization": f"Bearer {GLM_API_KEY}",
            "Content-Type": "application/json"
        }

        user_message = self.prepare_chunk_for_api(alpaca_chunk)

        payload = {
            "model": GLM_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            "temperature": 0.7
        }

        try:
            response = requests.post(GLM_API_URL, headers=headers, json=payload, timeout=120)
            response.raise_for_status()

            result = response.json()
            content = result['choices'][0]['message']['content']

            # Parse the JSON response
            # Remove markdown code blocks if present
            if content.startswith("```json"):
                content = content.split("```json")[1].split("```")[0].strip()
            elif content.startswith("```"):
                content = content.split("```")[1].split("```")[0].strip()

            converted_data = json.loads(content)

            # Ensure it's a list
            if not isinstance(converted_data, list):
                converted_data = [converted_data]

            return converted_data

        except requests.exceptions.HTTPError as e:
            # Handle rate limiting (429) with exponential backoff
            if e.response.status_code == 429 and retry_count < MAX_RETRIES:
                wait_time = RETRY_DELAY * (2 ** retry_count)  # Exponential backoff
                print(f"⚠️  Rate limit hit. Waiting {wait_time} seconds before retry {retry_count + 1}/{MAX_RETRIES}...")
                time.sleep(wait_time)
                return self.call_glm_api(alpaca_chunk, retry_count + 1)
            else:
                print(f"❌ API Error: {e}")
                raise
        except requests.exceptions.RequestException as e:
            print(f"❌ API Error: {e}")
            raise
        except json.JSONDecodeError as e:
            print(f"❌ JSON Parse Error: {e}")
            print(f"Response content: {content[:500]}")
            raise
        except KeyError as e:
            print(f"❌ Unexpected API response format: {e}")
            raise

    def convert_dataset(self):
        """Main conversion process with resume capability"""
        # Load dataset
        df = self.load_dataset()
        total_entries = len(df)

        # Calculate starting point
        start_index = self.progress["last_processed_index"] + 1

        if start_index > 0:
            print(f"🔄 Resuming from index {start_index} (already processed: {self.progress['total_processed']})")
        else:
            print(f"🚀 Starting conversion of {total_entries} entries")

        # Process in chunks
        for i in range(start_index, total_entries, CHUNK_SIZE):
            chunk_end = min(i + CHUNK_SIZE, total_entries)
            chunk_df = df.iloc[i:chunk_end]

            # Convert DataFrame chunk to list of dicts
            alpaca_chunk = []
            for _, row in chunk_df.iterrows():
                entry = {
                    "instruction": row.get("instruction", ""),
                    "input": row.get("input", ""),
                    "output": row.get("output", "")
                }
                alpaca_chunk.append(entry)

            print(f"\n📤 Processing chunk {i//CHUNK_SIZE + 1}/{(total_entries + CHUNK_SIZE - 1)//CHUNK_SIZE} (entries {i}-{chunk_end-1})")

            try:
                # Call API
                converted_chunk = self.call_glm_api(alpaca_chunk)

                # Add to converted data
                self.converted_data.extend(converted_chunk)

                # Update progress
                self.progress["last_processed_index"] = chunk_end - 1
                self.progress["total_processed"] += len(converted_chunk)

                # Save progress and data
                self.save_progress()
                self.save_converted_data()

                print(f"✅ Successfully converted {len(converted_chunk)} entries")
                print(f"📊 Total progress: {self.progress['total_processed']}/{total_entries}")

                # Rate limiting - wait between requests
                if chunk_end < total_entries:  # Don't wait after last chunk
                    print(f"⏳ Waiting {REQUEST_DELAY} seconds before next request...")
                    time.sleep(REQUEST_DELAY)

            except Exception as e:
                print(f"❌ Failed to process chunk {i}-{chunk_end-1}: {e}")
                self.progress["failed_chunks"].append({"start": i, "end": chunk_end - 1, "error": str(e)})
                self.save_progress()

                # Ask user if they want to continue
                user_input = input("\n⚠️  Error occurred. Continue with next chunk? (y/n): ")
                if user_input.lower() != 'y':
                    print("🛑 Stopping conversion. Progress saved. Run again to resume.")
                    return

        print(f"\n🎉 Conversion complete!")
        print(f"✅ Total converted: {self.progress['total_processed']}/{total_entries}")

        if self.progress["failed_chunks"]:
            print(f"\n⚠️  Failed chunks: {len(self.progress['failed_chunks'])}")
            for failed in self.progress["failed_chunks"]:
                print(f"  - Entries {failed['start']}-{failed['end']}: {failed['error']}")


def main():
    if not GLM_API_KEY:
        print("❌ Error: GLM_API_KEY not found in environment variables")
        print("Please create a .env file with your API key (see .env.example)")
        return

    converter = DatasetConverter()
    converter.convert_dataset()


if __name__ == "__main__":
    main()
