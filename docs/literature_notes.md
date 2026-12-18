# Literatür Notları

## [2] Doshi-Velez ve Kim (2017)
**Künye:** Doshi-Velez, F., Kim, B. "Towards A Rigorous Science of Interpretable Machine Learning". arXiv:1702.08608, 2017.

- **Problem:** Yorumlanabilirliğin (interpretability) ne olduğu ve nasıl ölçülmesi gerektiği konusunda literatürde bir uzlaşı bulunmaması; farklı değerlendirme yaklaşımlarının sistematik bir çerçeveye oturtulmamış olması.
- **Yöntem:** Yazarlar, yorumlanabilirlik değerlendirme yöntemleri için üç düzeyli bir sınıflandırma (taksonomi) önerir:
  - **Uygulama temelli (*application-grounded*):** Gerçek bir görevde alan uzmanları/kullanıcılarla yapılan değerlendirme.
  - **İnsan temelli (*human-grounded*):** Basitleştirilmiş görevlerde insan katılımcılarla yapılan değerlendirme.
  - **İşlevsel temelli (*functionally-grounded*):** İnsan katılımı olmadan, matematiksel veya vekil (proxy) ölçütlerle yapılan değerlendirme.
- **Bulgu/iddia:** Bir değerlendirme yönteminin seçimi, projenin olgunluk düzeyine, maliyetine ve hedeflerine bağlıdır; insan deneylerinin mümkün veya pratik olmadığı durumlarda işlevsel temelli vekil ölçütler geçerli ve sistematik bir başlangıç noktası sunar.
- **Projeyle ilişkisi:** Bu projede insan kullanıcı deneyleri yapılmadan uygulanan tutarlılık, kararlılık ve sadakat ölçütlerinin **işlevsel temelli (functionally-grounded)** değerlendirme kapsamında olduğunu kuramsal olarak konumlandırır ve gerekçelendirir.

## [3] Ribeiro, Singh, Guestrin (2016)
**Künye:** Ribeiro, M. T., Singh, S., Guestrin, C. "Why Should I Trust You?: Explaining the Predictions of Any Classifier". KDD 2016, ss. 1135–1144.

- **Problem:** Karmaşık modellerin tekil tahminlerine nasıl güvenileceği.
- **Yöntem:** LIME, modelden bağımsızdır. Açıklanan örneğin çevresinde rastgele bozulmuş örnekler üretir, bunları örneğe yakınlıklarına göre ağırlıklandırır ve yerel olarak daha basit, yorumlanabilir bir model (doğrusal) eğitir. SP-LIME ise birbirini tekrar etmeyen temsilî örnekleri seçerek modelin genel görünümünü verir.
- **Bulgu/iddia:** Yöntemin örnekleme gürültüsüne karşı oldukça dayanıklı olduğu belirtilir.
- **Projeyle ilişkisi:** LIME rastgele örneklemeye dayandığı için kararlılık testi (10 farklı tohum) bu iddiayı sınar. num_samples ve kernel_width ayarları sonuçları etkiler.

## [4] Lundberg ve Lee (2017)
**Künye:** Lundberg, S. M., Lee, S.-I. "A Unified Approach to Interpreting Model Predictions". NIPS 2017 (arXiv:1705.07874).

- **Problem:** Mevcut açıklama yöntemlerinin birbiriyle ilişkisi ve hangisinin tercih edileceği belirsizdi.
- **Yöntem:** LIME, DeepLIFT, LRP ve klasik Shapley yöntemlerini "toplamsal öznitelik atfı" ailesinde birleştirir: g(z') = φ0 + Σ φi z'i. Yerel doğruluk, eksiklik ve tutarlılık özelliklerini sağlayan tek çözüm Shapley değerleridir (SHAP). Tahmin için Kernel SHAP (Shapley çekirdeğiyle ağırlıklı doğrusal regresyon), Linear SHAP, Deep SHAP, Max SHAP önerilir.
- **Bulgu:** LIME'ın sezgisel seçilmiş çekirdek, kayıp ve düzenlileştirme terimleri Shapley değerlerini geri vermez; yerel doğruluk ve/veya tutarlılık ihlal edilebilir. Kullanıcı çalışmalarında SHAP insan açıklamalarıyla daha uyumludur.
- **Projeyle ilişkisi:** SHAP ve LIME'ın neden farklı gerekçeler üretebileceğini kuramsal olarak açıklar (tutarlılık testi). Linear SHAP, Lojistik Regresyon için katsayı × (değer − ortalama) biçimindedir; bu, yapay veri setinde sıra beklentisini etkiler.

## [5] Krishna ve ark. (2024)
**Künye:** Krishna, S., Han, T., Gu, A., Pombra, J., Jabbari, S., Wu, S., Lakkaraju, H. "The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective". Transactions on Machine Learning Research (TMLR), 2024.

- **Problem:** Aynı model tahmini için farklı açıklama yöntemleri (LIME, SHAP vb.) uygulandığında sıklıkla birbiriyle çelişen sonuçlar (açıklama anlaşmazlığı) üretmesi ve uygulamacıların bu durumda hangi açıklamaya güveneceğini bilememesi.
- **Yöntem:** 25 veri bilimciyle yarı yapılandırılmış görüşmeler yapılarak anlaşmazlığın pratikteki tanımı belirlenmiş (ilk k özniteliğin sırasının veya katkı yönünün/işaretinin farklı olması). Ardından 6 farklı ölçüt önerilmiş (feature agreement, rank agreement, sign agreement, signed rank agreement, Spearman sıra korelasyonu ve pairwise rank agreement). Bu ölçütlerle LIME, KernelSHAP ve gradyan tabanlı yöntemler tablo, metin ve görüntü veri setlerinde karşılaştırılmış ve bir kullanıcı çalışması yürütülmüştür.
- **Bulgu:** Kullanıcı çalışmasındaki yanıtların %68'i açıklamaların çoğunlukla (%50) veya tamamen (%18) çeliştiğini göstermiştir. Tablo verilerinde (ör. COMPAS) LIME ve KernelSHAP arasında ciddi anlaşmazlıklar gözlemlenmiştir (ör. k=5 için signed rank agreement = 0.177). İncelenen öznitelik sayısı (k) arttıkça anlaşmazlık da artmaktadır. Çelişki durumunda katılımcılar çoğunlukla SHAP'ı tercih etme eğilimindedir (sektörde %80, akademide %60).
- **Projeyle ilişkisi:** Projedeki tutarlılık (SHAP ve LIME karşılaştırması) testinin doğrudan kuramsal temelini oluşturur. Yalnızca ilk 5 öznitelik örtüşmesinin yeterli olmadığını; katkı yönü (sign) uyumunun ve Spearman sıra korelasyonunun da ölçülmesi gerektiğini gerekçelendirir.

## [6] Alvarez-Melis ve Jaakkola (2018)
**Künye:** Alvarez-Melis, D., Jaakkola, T. S. "On the Robustness of Interpretability Methods". 2018 ICML Workshop on Human Interpretability in Machine Learning (WHI 2018), Stockholm, 2018. arXiv:1806.08049.

- **Problem:** Açıklama yöntemleri tek bir girdi için üretildiğinden, açıklama kırılgan olabilir ve yanlış bir anlama hissi verebilir. Yazarlar, benzer girdilerin benzer açıklamalar üretmesi gerektiğini (açıklamaların kararlılığı, robustness) anlamlı bir açıklamanın ön koşulu olarak savunur.
- **Yöntem:** Kararlılık, açıklama fonksiyonunun yerel Lipschitz sürekliliği ile ölçülür: bir örneğin ε yarıçaplı komşuluğunda, açıklamadaki değişimin girdideki değişime oranının en büyük değeri aranır (Denklem 1). Bu değer Bayesçi optimizasyon ile tahmin edilir. Kategorik veriler için, test kümesindeki gerçek komşulara dayanan ayrık bir sürüm kullanılır (Denklem 2).
- **Deney:** LIME ve SHAP, UCI veri setlerinde (glass, wine, ionosphere, leukemia) ve Boston veri setinde rastgele orman, COMPAS'ta ise lojistik regresyon üzerinde sınanır. Gradyan tabanlı yöntemler MNIST ve ImageNet üzerinde LIME ile karşılaştırılır.
- **Bulgu:** Doğrusal bir SVM için LIME ve SHAP açıklamaları kararlıdır; doğrusal olmayan bir sinir ağında ise küçük komşuluklarda belirgin biçimde değişir (makaledeki Şekil 1). Yazarlar, incelenen yöntemlerin çoğunun girdideki küçük değişikliklere karşı kararlı olmadığını ve modelden bağımsız, pertürbasyon tabanlı yöntemlerin gradyan tabanlı olanlara göre daha kararsız olduğunu bildirir. MNIST'te en duyarlı yöntem LIME'dır.
- **Tartışma:** Açıklayıcının kararlılığı, modelin kendi kararlılığına bağlı olabilir. Amaç modeli ve olguyu anlamaksa, açıklamanın modelden bile daha kararlı olması gerektiği savunulur.
- **Projeyle ilişkisi:** Kararlılık testindeki %1, %3 ve %5 gürültü deneyi, tahmini değiştirmeyen küçük girdi değişikliklerine odaklanan bu çerçeveyle aynı sezgiyi taşır. Fark, makalenin en kötü durum (adversarial) komşuyu araması, bu projede ise rastgele gürültü kullanılmasıdır; dolayısıyla elde edilecek Lipschitz tahmini en kötü durumun bir alt sınırıdır ve bu sınırlılık raporda belirtilmelidir. 

## [7] Slack, Hilgard, Jia, Singh ve Lakkaraju (2020)
**Künye:** Slack, D., Hilgard, S., Jia, E., Singh, S., Lakkaraju, H. "Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods". *Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society (AIES 2020)*, New York, NY, USA, 2020. arXiv:1911.02508.

- **Problem:** Sağlık ve ceza adaleti gibi yüksek riskli alanlarda kara kutu modellerin sistematik hatalarını ve önyargılarını tespit etmek için kullanılan LIME ve SHAP gibi girdi pertürbasyonuna dayalı açıklama yöntemlerinin manipülasyona açık ve güvenilmez olabilmesi.
- **Yöntem:** Yazarlar, herhangi bir önyargılı sınıflandırıcıyı gizleyebilen bir "iskele" (scaffolding) tekniği önerir. Bu yöntemde, sınıflandırıcı gerçek veri dağılımı üzerinde önyargılı tahminler üretmeye devam ederken, pertürbasyonla oluşturulan dağılım dışı örneklerde saldırganın belirlediği masum açıklamaları üretecek şekilde davranır.
- **Bulgu:** COMPAS dahil olmak üzere gerçek dünya veri setleri üzerinde yapılan değerlendirmelerde, aşırı önyargılı (ör. ırkçı) modellerin LIME ve SHAP'ı kolaylıkla yanıltarak altta yatan önyargıyı yansıtmayan zararsız açıklamalar ürettirebildiği gösterilmiştir.
- **Projeyle ilişkisi:** LIME ve SHAP'ın yalnızca gürültüye karşı değil, aynı zamanda kasıtlı saldırılara ve dağılım dışı (out-of-distribution) pertürbasyonlara karşı da kırılgan olduğunu gösterir. Projenin güvenilirlik ve sınırlılık tartışmalarında, bu yöntemlere körü körüne güvenilmemesi gerektiğini destekleyen temel bir referanstır.

## [8] Hooker, Erhan, Kindermans ve Kim (2019)
**Künye:** Hooker, S., Erhan, D., Kindermans, P.-J., Kim, B. "A Benchmark for Interpretability Methods in Deep Neural Networks". *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, Vancouver, BC, Canada, 2019. arXiv:1806.10758.

- **Problem:** En önemli öznitelikleri ortalama veya sabit bir değerle değiştirerek modeli yeniden eğitmeden yapılan geleneksel sadakat (fidelity) ölçümlerinin, modelin eğitildiği dağılıma ait olmayan yapay veriler (distribution shift) üretmesi. Bu durum, doğruluktaki düşüşün iyi bir açıklamadan mı yoksa verideki yapay bozulmadan mı kaynaklandığını ayırt etmeyi imkânsız kılar.
- **Yöntem:** Yazarlar, daha titiz bir değerlendirme ölçütü olarak **ROAR** (*RemOve And Retrain*) yöntemini önerir. En önemli öznitelikler yalnızca test kümesinde değil, hem eğitim hem de test kümelerinde çıkarılır ve model sıfırdan yeniden eğitilerek test doğruluğu ölçülür.
- **Deney:** ResNet-50 modeli ile ImageNet, Birdsnap ve Food 101 görüntü veri setlerinde 18 tahmin edici ve farklı bozulma oranları (t = [0, 10, 30, 50, 70, 90]) test edilmiş; ayrıca kontrollü bir yapay veri setinde en iyi (`truth`), rastgele (`random`) ve en kötü (`inverse`) sıralamalar karşılaştırılmıştır.
- **Bulgu:** Model yeniden eğitilmediğinde, rastgele yapılan %90'lık bir değişiklik bile temiz veride %76.68 olan doğruluğu %0.5'e düşürmektedir. Yapay veride yeniden eğitim olmadan en kötü sıralama (`inverse`) bile bilgilendirici görünürken, ROAR ile doğruluk gerçekten bilgi taşıyan özniteliklere ulaşılana kadar (%75) düşmemiştir.
- **Projeyle ilişkisi:** Projedeki gerçek veri seti sadakat testi, modeli yeniden eğitmeden en önemli 3 özniteliği ortalama değerleriyle değiştiren geleneksel yöntemi kullanmaktadır. Hooker ve ark. [7], bu yaklaşımın temel metodolojik sınırlılığını (dağılım kayması) tartışma bölümünde açıklamak için kullanılacaktır.

## [9] Visani, Bagli, Chesani, Poluzzi ve Capuzzo (2022)
**Künye:** Visani, G., Bagli, E., Chesani, F., Poluzzi, A., Capuzzo, D. "Statistical Stability Indices for LIME: Obtaining Reliable Explanations for Machine Learning Models". *Journal of the Operational Research Society*, 73(1), 91–101, 2022. arXiv:2001.11757.

- **Problem:** LIME rastgele gürültüyle örneklem ürettiği için, aynı koşullar altında birden fazla kez çalıştırıldığında farklı açıklamalar (farklı öznitelikler veya farklı ağırlıklar) üretebilmektedir. Ayrıca yüksek boyutlu veri setlerinde LIME'ın ilgili ve ilgisiz öznitelikleri ayırt etme etkinliği düşer.
- **Yöntem:** Aynı koşullar altında tekrarlanan n LIME çalıştırmasının kararlılığını ölçmek için birbirini tamamlayan iki istatistiksel indeks önerilir:
  - **Variables Stability Index (VSI):** Çalıştırmalar boyunca en önemli ilk k öznitelik arasındaki ortak özniteliklerin ortalama yüzdesini hesaplar.
  - **Coefficients Stability Index (CSI):** Her özniteliğe atanan ağırlıkların (katsayıların) tutarlılığını, her çalıştırma çifti için bir açıklamadaki ağırlığın diğerinin güven aralığı içinde kalıp kalmadığını kontrol ederek ölçer.
- **Bulgu:** Yöntem bir Kredi Riski (Credit Risk) veri seti üzerinde sınanmış; LIME açıklamalarının güvenilir kabul edilebilmesi için bu iki indeksle kararlılık değerlendirmesinin yapılmasının kritik olduğu ve yüksek boyutlu verilerde öznitelik seçiminin önemli olduğu vurgulanmıştır.
- **Projeyle ilişkisi:** Projedeki LIME kararlılık testiyle (aynı örnek üzerinde 10 farklı çalıştırma) doğrudan örtüşür. Raporda ve deneylerde Jaccard benzerliğine ek olarak VSI ve CSI indeksleri de kullanılarak kararlılık daha kapsamlı değerlendirilecektir.