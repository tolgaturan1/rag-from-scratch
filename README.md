# Hybrid RAG Lab

Hybrid RAG Lab, beş teknik belgede soru sorabileceğin bir Python demosu. FAISS ve BM25 ile ilgili metin parçalarını bulur, iki aramanın sonuçlarını Reciprocal Rank Fusion (RRF) ile birleştirir ve kaynak konumlarını gösterir. İstersen bulunan parçaları yerel bir Ollama modeline vererek cevap üretebilirsin.

## Hızlı başlangıç

Windows ve Python 3.12 ile proje klasöründe aşağıdaki PowerShell komutlarını çalıştır. İndirme betiği mevcut belgelerin SHA-256 özetini kontrol eder ve doğrulanmış dosyaları tekrar indirmez.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_docs.py
.\.venv\Scripts\python.exe -X utf8 demo.py
```

VS Code'da `.venv\Scripts\python.exe` yorumlayıcısını seçip `demo.py` dosyasında **Run Python File** düğmesine de basabilirsin. `Soru>` göründüğünde aşağıdaki örneği dene. Boş Enter programı kapatır.

```text
Soru> What is retrieval augmented generation for knowledge-intensive NLP?
```

Demo cevabı destekleyebilecek alıntıları terminalde gösterir. `[rag_original_paper.pdf:2]` atfı PDF'in ikinci sayfasını, Markdown atıflarındaki sayı ise metin bölümünü gösterir. Belgeler İngilizce olduğu için İngilizce sorularla başla.

`tiktoken` ilk çalıştırmada `cl100k_base` sözlüğünü `data/tiktoken-cache/` içine indirir ve sonraki açılışlarda önbellekten yükler. Arama indeksi oturum başında bir kez bellekte kurulur.

## Arama nasıl çalışıyor?

1. **Belge okuma.** PDF sayfaları PyMuPDF ile, Markdown bölümleri başlıklarına göre okunur. Her kayıt kaynak dosyayı ve konumunu taşır.
2. **Parçalama.** Demo metni önce paragraf, sonra satır ve cümle sınırlarını deneyerek en fazla 512 tokenlık parçalara böler. Kodda 512 tokenlık ve 64 token örtüşmeli sabit pencere yöntemi de bulunur.
3. **Hibrit arama.** BM25, sorgudaki terimlerle eşleşen parçaları sıralar. TF-IDF ve TruncatedSVD, metinleri vektörlere dönüştürür. FAISS normalize edilmiş vektörlerin benzerliğine göre ayrı bir sıralama üretir. RRF bu iki sıralamayı birleştirir.
4. **Çıktı.** Varsayılan mod, en iyi eşleşmelerden kaynaklı alıntılar gösterir. Ollama seçildiğinde bulunan parçalar modelin cevap bağlamı olarak kullanılır.

## Yerel modelle cevap üretme

Ollama çalışıyorsa ve model kuruluysa aşağıdaki komutla cevap üretebilirsin. Her iddianın yanında bir kaynak etiketi ve o kaynakta doğrulanmış bir alıntı görünür. Kontrol, alıntının arama sonucunda yer aldığını doğrular. İddianın alıntıdan çıkarılıp çıkarılamadığı ayrıca değerlendirilmelidir. Model boş, hatalı veya doğrulanamayan bir cevap döndürürse demo doğrudan kaynak alıntılarını gösterir.

```powershell
.\.venv\Scripts\python.exe -X utf8 demo.py --model qwen2.5:1.5b
```

Terminal oturumunda model seçimini korumak için `$env:RAG_OLLAMA_MODEL = "qwen2.5:1.5b"` kullanabilirsin. Vektör aramasında bir Sentence Transformers modeli denemek için önce `python -m pip install -r requirements-embeddings.txt` komutunu sanal ortamda çalıştır, ardından demoya `--embedding-model MODEL_ADI_VEYA_YOLU` ekle.

## Arama doğrulaması

```powershell
.\.venv\Scripts\python.exe -X utf8 -m eval.evaluate
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

Varsayılan ayarlarla beş belgeden **358 parça** üretildi. Belge ölçümü doğru kaynağın sırasını, kanıt kapsamı ise soru için etiketlenen tüm metinlerin ilk beş parça içinde bulunmasını ölçer.

| Ölçüm | Sonuç |
| --- | --- |
| Belge Hit@5 | 6/6 |
| Belge MRR@5 | 1.000 |
| Tam kanıt kapsamı@5 | 6/6 |

Otomatik testler geçerli atfı, yanlış kaynağı, eşleşmeyen alıntıyı, eksik alanları ve boş model cevabını kontrol eder. Üretilen cevapların anlamsal doğruluğu bu ölçümlerin kapsamı dışındadır.

## Kaynak belgeler

- [Orijinal RAG makalesi, v4](https://arxiv.org/pdf/2005.11401v4)
- [Qwen2.5 teknik raporu, v2](https://arxiv.org/pdf/2412.15115v2)
- [DeepSeek-R1 makalesi, v2](https://arxiv.org/pdf/2501.12948v2)
- [FastAPI README](https://github.com/fastapi/fastapi/blob/6847b5dacdc37340157520dd47fb4a3657439796/README.md)
- [vLLM README](https://github.com/vllm-project/vllm/blob/441a9755dd4fdc810eec4778c5acba2d8d2ac85a/README.md)

## Proje dosyaları

| Dosya | Görevi |
| --- | --- |
| `demo.py` | Etkileşimli terminal demosu |
| `scripts/download_docs.py` | Kaynak belgeleri indirme |
| `src/ingestion.py` | PDF ve Markdown okuma ve kaynak konumlarını saklama |
| `src/chunker.py` | Token tabanlı parçalama |
| `src/retrieval.py` | BM25, FAISS ve RRF ile arama |
| `src/answer.py` | Kaynak alıntıları ve Ollama entegrasyonu |
| `eval/evaluate.py` | Belge sırası ve kanıt kapsamı ölçümü |
| `tests/test_answer.py` | Atıf ve alıntı doğrulama testleri |
