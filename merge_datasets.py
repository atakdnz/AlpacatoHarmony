import os
import sys
import json

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# File paths
MAIN_FILE = "converted_data.json"
FAILED_FILE = "converted_data_failed.json"
OUTPUT_FILE = "converted_data_combined.json"


def merge_datasets():
    """Merge main converted data with recovered failed chunk data"""

    print(f"\n{'='*60}")
    print(f"🔀 DATASET MERGER")
    print(f"{'='*60}\n")

    # Check if files exist
    if not os.path.exists(MAIN_FILE):
        print(f"❌ Main file not found: {MAIN_FILE}")
        return

    if not os.path.exists(FAILED_FILE):
        print(f"❌ Failed chunks file not found: {FAILED_FILE}")
        print(f"💡 Run process_failed_chunks.py first to recover failed entries")
        return

    # Load main data
    print(f"📂 Loading main data from: {MAIN_FILE}")
    with open(MAIN_FILE, 'r', encoding='utf-8') as f:
        main_data = json.load(f)
    print(f"✅ Loaded {len(main_data)} entries from main file")

    # Load failed chunks data
    print(f"📂 Loading recovered data from: {FAILED_FILE}")
    with open(FAILED_FILE, 'r', encoding='utf-8') as f:
        failed_data = json.load(f)
    print(f"✅ Loaded {len(failed_data)} entries from failed chunks file")

    # Merge
    print(f"\n🔀 Merging datasets...")
    combined_data = main_data + failed_data

    # Show statistics
    print(f"\n📊 Statistics:")
    print(f"  Main file entries: {len(main_data)}")
    print(f"  Recovered entries: {len(failed_data)}")
    print(f"  Combined total: {len(combined_data)}")

    # Check against expected total
    EXPECTED_TOTAL = 51563
    missing = EXPECTED_TOTAL - len(combined_data)
    print(f"\n📈 Dataset Status:")
    print(f"  Expected total: {EXPECTED_TOTAL}")
    print(f"  Current total: {len(combined_data)}")
    if missing > 0:
        print(f"  ⚠️  Still missing: {missing} entries ({missing/EXPECTED_TOTAL*100:.2f}%)")
    else:
        print(f"  ✅ Complete! No missing entries")

    # Confirm merge
    user_input = input(f"\n💾 Save combined data to {OUTPUT_FILE}? (y/n): ")
    if user_input.lower() != 'y':
        print("🛑 Merge cancelled.")
        return

    # Save combined data
    print(f"\n💾 Saving combined data...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(combined_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Combined data saved to: {OUTPUT_FILE}")
    print(f"📊 Total entries: {len(combined_data)}")

    # Ask if user wants to replace main file
    replace_input = input(f"\n⚠️  Replace {MAIN_FILE} with combined data? (y/n): ")
    if replace_input.lower() == 'y':
        # Backup original
        backup_file = f"{MAIN_FILE}.backup"
        print(f"📦 Creating backup: {backup_file}")

        with open(MAIN_FILE, 'r', encoding='utf-8') as f_in:
            with open(backup_file, 'w', encoding='utf-8') as f_out:
                f_out.write(f_in.read())

        # Replace main file
        with open(MAIN_FILE, 'w', encoding='utf-8') as f:
            json.dump(combined_data, f, ensure_ascii=False, indent=2)

        print(f"✅ {MAIN_FILE} updated with combined data")
        print(f"📦 Original backed up to: {backup_file}")

    print(f"\n{'='*60}")
    print(f"✅ MERGE COMPLETE!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    merge_datasets()
