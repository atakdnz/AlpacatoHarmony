# Alpaca to Harmony Format Converter

Bu proje, Alpaca formatındaki veri setini OpenAI Harmony (gpt-oss) formatına dönüştürmek için GLM API kullanan bir Python scriptidir.

## Özellikler

- ✅ 50k+ veri girişini 10'luk chunk'lar halinde işler
- ✅ Resume özelliği - kesintide kaldığınız yerden devam edebilirsiniz
- ✅ Progress tracking - ilerleme otomatik kaydedilir
- ✅ Hata yönetimi - başarısız chunk'lar loglanır
- ✅ HuggingFace'den direkt veri çekme
- ✅ Dataset cache - indirilen veri yerel olarak kaydedilir
- ✅ Rate limiting - API limitlerini aşmamak için otomatik bekleme
- ✅ Retry logic - 429 hatalarında exponential backoff ile tekrar deneme

## Kurulum

1. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

2. `.env` dosyası oluşturun:
```bash
cp .env.example .env
```

3. `.env` dosyasını düzenleyerek GLM API key'inizi ekleyin:
```
GLM_API_KEY=your_actual_api_key_here
GLM_API_URL=https://api.z.ai/api/paas/v4/chat/completions
GLM_MODEL=glm-4.6

# Rate limiting settings - CODING PLAN LITE için optimize edilmiş
# Lite plan: ~120 prompts/5 saat = ~24 prompts/saat = ~1 request/2.5 dakika
REQUEST_DELAY=10       # 10 saniye - her API call arasındaki bekleme (güvenli)
MAX_RETRIES=5          # 429 hatası durumunda max retry sayısı
RETRY_DELAY=30         # 30 saniye - ilk retry bekleme süresi (exponential backoff)
```

## Kullanım

Scripti çalıştırmak için:

```bash
python convert_dataset.py
```

### İlk Çalıştırma
- Dataset HuggingFace'den otomatik indirilir ve `dataset_cache.csv` olarak kaydedilir
- Sonraki çalıştırmalarda cache'den okunur (yeniden indirme yok)
- 10'luk chunk'lar halinde GLM API'ye gönderilir
- Her chunk işlendikten sonra progress kaydedilir
- Her request arasında `REQUEST_DELAY` kadar beklenir (Lite plan için önerilen: 10 saniye)

### Kesintiden Sonra Devam Etme
- Script'i tekrar çalıştırmanız yeterli
- `progress.json` dosyasından kaldığınız yeri otomatik bulur
- İşleme kaldığınız yerden devam eder
- Dataset cache'den hızlıca yüklenir

### Rate Limiting ve Retry Logic (Coding Plan Lite için Optimize Edilmiş)
- **Önerilen Ayarlar**:
  - REQUEST_DELAY=10 (her chunk arasında 10 saniye)
  - Lite plan: ~120 prompts/5 saat = saatte ~24 request
  - 10 saniye bekleme = saatte 360 request kapasitesi (güvenli marj)

- **429 (Too Many Requests) Hatası**: Otomatik olarak exponential backoff ile tekrar dener
  - İlk retry: 30 saniye bekler
  - İkinci retry: 60 saniye bekler
  - Üçüncü retry: 120 saniye bekler
  - Dördüncü retry: 240 saniye bekler
  - Beşinci retry: 480 saniye bekler
  - Toplam 5 kere dener

- `.env` dosyasından bu değerleri ayarlayabilirsiniz

### Hata Durumunda
- Bir chunk başarısız olursa (retry'lar tükenirse), hata loglanır
- Devam etmek isteyip istemediğiniz sorulur
- "y" ile bir sonraki chunk'a geçebilirsiniz
- "n" ile güvenli şekilde durabilirsiniz (progress kaydedilir)

## Dosya Yapısı

```
AlpacatoHarmony/
├── convert_dataset.py      # Ana conversion scripti
├── requirements.txt         # Python dependencies
├── .env                     # API credentials (kendiniz oluşturacaksınız)
├── .env.example            # .env şablon dosyası
├── .gitignore              # Git ignore rules
├── progress.json           # İlerleme kaydı (otomatik oluşur)
├── converted_data.json     # Dönüştürülmüş veriler (otomatik oluşur)
├── dataset_cache.csv       # Dataset cache (otomatik oluşur)
└── README.md               # Bu dosya
```

## Çıktı Formatı

### Alpaca Formatı (Girdi)
```json
{
  "instruction": "Kullanıcının talimatı",
  "input": "Ek bağlam (opsiyonel)",
  "output": "Alpaca modelinin cevabı"
}
```

### Harmony Formatı (Çıktı)
```json
{
  "messages": [
    {
      "role": "user",
      "content": "Birleştirilmiş talep"
    },
    {
      "role": "assistant",
      "content": [
        {
          "type": "channel",
          "name": "analysis",
          "content": "İçsel düşünce zinciri (GLM tarafından oluşturulur)"
        },
        {
          "type": "channel",
          "name": "final",
          "content": "Nihai cevap (Alpaca output'u)"
        }
      ]
    }
  ]
}
```

## İpuçları

1. **API Rate Limiting (Coding Plan Lite)**:
   - **Önerilen**: `REQUEST_DELAY=10` (her chunk arasında 10 saniye)
   - Lite plan: ~120 prompts/5 saat limiti
   - 10 saniye ile 51,563 entry'yi işlemek: ~5,157 request × 10 saniye = ~14.3 saat
   - Eğer hala 429 alıyorsanız `REQUEST_DELAY=15` veya daha yüksek deneyin
   - `.env` dosyasından `REQUEST_DELAY=10` şeklinde değiştirebilirsiniz

2. **Chunk Boyutu**:
   - Varsayılan 10 entry
   - Daha büyük chunk'lar daha az API call gerektirir ama daha uzun yanıt süresi
   - Değiştirmek için `convert_dataset.py` içindeki `CHUNK_SIZE` değişkenini düzenleyin

3. **Progress Kontrolü**:
   - `progress.json` dosyasını kontrol ederek ilerlemeyi görebilirsiniz
   - Console'da real-time progress gösterilir

4. **Manuel Restart**:
   - Baştan başlamak istiyorsanız `progress.json` ve `converted_data.json` dosyalarını silin
   - Dataset cache'i silmek isterseniz `dataset_cache.csv` dosyasını silin

5. **Cache Temizleme**:
   - Dataset'i yeniden indirmek isterseniz `dataset_cache.csv` dosyasını silin
   - Script bir sonraki çalıştırmada yeniden indirecektir

## Sorun Giderme

### "GLM_API_KEY not found" hatası
- `.env` dosyasının oluşturulduğundan emin olun
- API key'in doğru girildiğini kontrol edin

### 429 Too Many Requests Hatası
- Script otomatik olarak exponential backoff ile tekrar dener
- Eğer tüm retry'lar tükenirse, `REQUEST_DELAY` değerini artırın
- `.env` dosyasından `MAX_RETRIES` ve `RETRY_DELAY` değerlerini ayarlayabilirsiniz

### API Timeout
- İnternet bağlantınızı kontrol edin
- `timeout=120` değerini artırabilirsiniz (convert_dataset.py içinde)

### JSON Parse Error
- GLM API'nin yanıtı beklenmeyen formatta olabilir
- Console'da gösterilen yanıtı kontrol edin
- Script otomatik olarak markdown code block'larını temizlemeye çalışır

## Lisans

MIT License
