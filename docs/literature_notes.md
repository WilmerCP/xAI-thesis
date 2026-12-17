# Literatür Notları

## [2] Ribeiro, Singh, Guestrin (2016)
**Künye:** Ribeiro, M. T., Singh, S., Guestrin, C. "Why Should I Trust You?: Explaining the Predictions of Any Classifier". KDD 2016, ss. 1135–1144.

- **Problem:** Karmaşık modellerin tekil tahminlerine nasıl güvenileceği.
- **Yöntem:** LIME, modelden bağımsızdır. Açıklanan örneğin çevresinde rastgele bozulmuş örnekler üretir, bunları örneğe yakınlıklarına göre ağırlıklandırır ve yerel olarak daha basit, yorumlanabilir bir model (doğrusal) eğitir. SP-LIME ise birbirini tekrar etmeyen temsilî örnekleri seçerek modelin genel görünümünü verir.
- **Bulgu/iddia:** Yöntemin örnekleme gürültüsüne karşı oldukça dayanıklı olduğu belirtilir.
- **Projeyle ilişkisi:** LIME rastgele örneklemeye dayandığı için kararlılık testi (10 farklı tohum) bu iddiayı sınar. num_samples ve kernel_width ayarları sonuçları etkiler.

## [3] Lundberg ve Lee (2017)
**Künye:** Lundberg, S. M., Lee, S.-I. "A Unified Approach to Interpreting Model Predictions". NIPS 2017 (arXiv:1705.07874).

- **Problem:** Mevcut açıklama yöntemlerinin birbiriyle ilişkisi ve hangisinin tercih edileceği belirsizdi.
- **Yöntem:** LIME, DeepLIFT, LRP ve klasik Shapley yöntemlerini "toplamsal öznitelik atfı" ailesinde birleştirir: g(z') = φ0 + Σ φi z'i. Yerel doğruluk, eksiklik ve tutarlılık özelliklerini sağlayan tek çözüm Shapley değerleridir (SHAP). Tahmin için Kernel SHAP (Shapley çekirdeğiyle ağırlıklı doğrusal regresyon), Linear SHAP, Deep SHAP, Max SHAP önerilir.
- **Bulgu:** LIME'ın sezgisel seçilmiş çekirdek, kayıp ve düzenlileştirme terimleri Shapley değerlerini geri vermez; yerel doğruluk ve/veya tutarlılık ihlal edilebilir. Kullanıcı çalışmalarında SHAP insan açıklamalarıyla daha uyumludur.
- **Projeyle ilişkisi:** SHAP ve LIME'ın neden farklı gerekçeler üretebileceğini kuramsal olarak açıklar (tutarlılık testi). Linear SHAP, Lojistik Regresyon için katsayı × (değer − ortalama) biçimindedir; bu, yapay veri setinde sıra beklentisini etkiler.

## [4] Krishna ve ark. (2024)
**Künye:** Krishna, S., Han, T., Gu, A., Pombra, J., Jabbari, S., Wu, S., Lakkaraju, H. "The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective". Transactions on Machine Learning Research (TMLR), 2024.

- **Problem:** Aynı model tahmini için farklı açıklama yöntemleri (LIME, SHAP vb.) uygulandığında sıklıkla birbiriyle çelişen sonuçlar (açıklama anlaşmazlığı) üretmesi ve uygulamacıların bu durumda hangi açıklamaya güveneceğini bilememesi.
- **Yöntem:** 25 veri bilimciyle yarı yapılandırılmış görüşmeler yapılarak anlaşmazlığın pratikteki tanımı belirlenmiş (ilk k özniteliğin sırasının veya katkı yönünün/işaretinin farklı olması). Ardından 6 farklı ölçüt önerilmiş (feature agreement, rank agreement, sign agreement, signed rank agreement, Spearman sıra korelasyonu ve pairwise rank agreement). Bu ölçütlerle LIME, KernelSHAP ve gradyan tabanlı yöntemler tablo, metin ve görüntü veri setlerinde karşılaştırılmış ve bir kullanıcı çalışması yürütülmüştür.
- **Bulgu:** Kullanıcı çalışmasındaki yanıtların %68'i açıklamaların çoğunlukla (%50) veya tamamen (%18) çeliştiğini göstermiştir. Tablo verilerinde (ör. COMPAS) LIME ve KernelSHAP arasında ciddi anlaşmazlıklar gözlemlenmiştir (ör. k=5 için signed rank agreement = 0.177). İncelenen öznitelik sayısı (k) arttıkça anlaşmazlık da artmaktadır. Çelişki durumunda katılımcılar çoğunlukla SHAP'ı tercih etme eğilimindedir (sektörde %80, akademide %60).
- **Projeyle ilişkisi:** Projedeki tutarlılık (SHAP ve LIME karşılaştırması) testinin doğrudan kuramsal temelini oluşturur. Yalnızca ilk 5 öznitelik örtüşmesinin yeterli olmadığını; katkı yönü (sign) uyumunun ve Spearman sıra korelasyonunun da ölçülmesi gerektiğini gerekçelendirir.