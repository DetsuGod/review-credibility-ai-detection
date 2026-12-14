# Tài liệu tham khảo: Phân tích độ tin cậy và nhận diện nội dung tạo sinh bằng AI trong đánh giá trực tuyến

Tổng số tài liệu đã kiểm chứng và khử trùng: **46 công trình** (gồm **31 công trình uy tín gần đây 2021-2026** và **15 nghiên cứu kinh điển đại diện 1996-2020**), tổng hợp từ toàn bộ thành viên Nhóm 4 (Lên, Khánh, Hải, Lâm, Kiệt) và đồng bộ 100% với `BaiTap/01_KhaoSatTongQuan/Plan.xlsx`.

---

## Phần I. Các công trình uy tín gần đây (2021-2026)

## 1. Burst-Aware Hybrid Temporal-Graph Model for Yelp Fraud Detection / Jain & Jain, 2026
```bibtex
@inproceedings{jain_2026_burst,
  title={Burst-Aware Hybrid Temporal-Graph Model for Yelp Fraud Detection},
  author={Jain, Ruchi and Jain, Ajit Kumar},
  booktitle={Proceedings of the International Conference on Responsible, Risk-aware, and Reliable AI (RRRAI 2026)},
  year={2026},
  note={Ban dung thu cong tu tai lieu PDF luu tru cua nhom}
}
```
**Đóng góp:** Nghiên cứu đề xuất kiến trúc kết hợp bộ mã hóa thuộc tính, mạng đồ thị đa quan hệ (RelGNN) và mạng GRU theo cửa sổ bùng nổ cùng hàm mất mát Focal/Weighted BCE cho bài toán phát hiện gian lận review mất cân bằng cao trên Yelp. Đồ án kế thừa có chọn lọc nhánh hợp nhất chú ý thuộc tính thuần văn bản (Inductive Attribute-Attention) để đối chứng trên bộ đa miền Deception.

---

## 2. CoCoNUTS: Concentrating on Content while Neglecting Uninformative Textual Styles for AI-Generated Peer Review Detection / Chen et al., 2026
```bibtex
@inproceedings{chen2026coconuts,
  title={CoCoNUTS: Concentrating on Content while Neglecting Uninformative Textual Styles for AI-Generated Peer Review Detection},
  author={Chen, Yihan and Chen, Jiawei and Mo, Guozhao and Chen, Xuanang and He, Ben and Han, Xianpei and Sun, Le},
  booktitle={Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2026},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/2026.acl-long.1240}
}
```
**Đóng góp:** Nghiên cứu năm 2026 đề xuất cơ chế tập trung vào nội dung và loại bỏ lối tắt phong cách không mang thông tin (CoCoNUTS/CoCoDet) khi phát hiện văn bản do AI tạo sinh. Ý tưởng hàm mất mát chống lối tắt này là nguồn cảm hứng trực tiếp cho nhánh đối chứng DeBERTa-v3 CoCoDet ở Tầng 1 của đồ án.

---

## 3. Sem-Detect: Semantic Level Detection of AI Generated Peer-Reviews / Duarte et al., 2026
```bibtex
@inproceedings{duarte2026semdetect,
  title={Sem-Detect: Semantic Level Detection of AI Generated Peer-Reviews},
  author={Duarte, Andr{\'e} V. and Tufts, Brian and Oke, Aditya and Fang, Fei and Oliveira, Arlindo L. and Li, Lei},
  booktitle={Proceedings of the International Conference on Machine Learning (ICML)},
  year={2026},
  doi={10.48550/arXiv.2605.21713}
}
```
**Đóng góp:** Nghiên cứu năm 2026 khai thác tín hiệu ngữ nghĩa sâu (Sem-Detect) để phát hiện văn bản bình duyệt do AI sinh, giúp giảm sự phụ thuộc vào thống kê bề mặt và cải thiện độ bền vững ngoài miền.

---

## 4. AI vs. human: A large-scale analysis of AI-generated fake reviews, human-generated fake reviews and authentic reviews / Zhao et al., 2025
```bibtex
@article{zhao2025aivshuman,
  title={AI vs. human: A large-scale analysis of AI-generated fake reviews, human-generated fake reviews and authentic reviews},
  author={Zhao, Yuexin and Tang, Siyi and Zhang, Hongyu and Lyu, Long},
  journal={Journal of Retailing and Consumer Services},
  volume={87},
  pages={104400},
  year={2025},
  publisher={Elsevier},
  doi={10.1016/j.jretconser.2025.104400}
}
```
**Đóng góp:** Nghiên cứu quy mô lớn năm 2025 phân tích đồng thời ba nhóm đánh giá (AI tạo sinh, người viết giả và người viết thật), khẳng định hai bài toán nhận diện văn bản AI và phát hiện người viết giả mang bản chất ngôn ngữ khác biệt và cần xử lý tách bạch như kiến trúc hai tầng của đồ án.

---

## 5. AiMNLP@DravidianLangTech 2025: Unmask It! AI-Generated Product Review Detection in Dravidian Languages / De et al., 2025
```bibtex
@inproceedings{de2025aimnlp,
  title={AiMNLP@DravidianLangTech 2025: Unmask It! AI-Generated Product Review Detection in Dravidian Languages},
  author={De, Somsubhra and Vats, Advait},
  booktitle={Proceedings of the Fifth Workshop on Speech, Vision, and Language Technologies for Dravidian Languages (DravidianLangTech)},
  pages={166--175},
  year={2025},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/2025.dravidianlangtech-1.9}
}
```
**Đóng góp:** Báo cáo tổng kết tác vụ chung năm 2025 về phát hiện đánh giá sản phẩm do AI tạo sinh trong ngôn ngữ ít tài nguyên, đối chiếu hiệu năng giữa các họ mô hình cổ điển và Transformer tinh chỉnh.

---

## 6. Attention-based BiLSTM with positional embeddings for fake review detection / Chen et al., 2025
```bibtex
@article{chen_2025_posatt,
  title={Attention-based BiLSTM with positional embeddings for fake review detection},
  author={Chen, Jindong and Zhang, Tian and Yan, Zhihua and Zheng, Zhichao and Zhang, Wen and Zhang, Jian},
  journal={Journal of Big Data},
  volume={12},
  number={1},
  pages={83},
  year={2025},
  publisher={Springer},
  doi={10.1186/s40537-025-01130-9}
}
```
**Đóng góp:** Nghiên cứu giải quyết hạn chế bỏ sót ngữ cảnh vị trí từ của BiLSTM trên bài đánh giá dài bằng cách đề xuất mã hóa vị trí không âm (NN-SPE) kết hợp cơ chế chú ý lai toàn cục và cục bộ (HAM). Mô hình thuần văn bản đạt F1 89,22% trên bộ Ott OpSpam và 82,67% khi ghép RoBERTa trên Yelp Hotel, đồng thời cho phép trích trọng số chú ý để giải thích từ khóa.

---

## 7. Detecting LLM-Generated Peer Reviews / Rao et al., 2025
```bibtex
@article{rao2025detecting,
  title={Detecting LLM-Generated Peer Reviews},
  author={Rao, Vishisht Srihari and Kumar, Aounon and Lakkaraju, Himabindu and Shah, Nihar B.},
  journal={PLoS ONE},
  year={2025},
  doi={10.1371/journal.pone.0331871}
}
```
**Đóng góp:** Nghiên cứu trên PLoS ONE 2025 phân tích dấu hiệu ngôn ngữ của các bài bình duyệt khoa học do LLM tạo ra và chỉ ra rằng mô hình phát hiện rất nhạy với độ dài và sự thay đổi phiên bản mô hình sinh, nhấn mạnh yêu cầu giám sát trôi phân phối.

---

## 8. Evaluating LLMs on Deceptive Text Across Cultures / Papantoniou et al., 2025
```bibtex
@inproceedings{papantoniou_2025_deceptive,
  title={Evaluating LLMs on Deceptive Text Across Cultures},
  author={Papantoniou, Katerina and Papadakos, Panagiotis and Plexousakis, Dimitris},
  booktitle={Proceedings of the 15th International Conference on Recent Advances in Natural Language Processing (RANLP 2025)},
  pages={884--893},
  year={2025},
  doi={10.26615/978-954-452-098-4-101}
}
```
**Đóng góp:** Nghiên cứu khảo sát mức độ nắm bắt tín hiệu ngôn ngữ lừa dối của các mô hình ngôn ngữ lớn mã nguồn mở dưới các chế độ zero-shot, one-shot và tinh chỉnh hiệu quả tham số rsLoRA. Công trình cung cấp công thức cấu hình rsLoRA chuẩn hóa (r=16, alpha=8, dropout=0,05) và mã nguồn mở, làm cơ sở trực tiếp cho nhánh tinh chỉnh Qwen2.5-3B trong đồ án.

---

## 9. Hidden in Plain Sight: Deception Detection Capabilities of LLMs / Miah et al., 2025
```bibtex
@inproceedings{miah_2025_hidden,
  title={Hidden in Plain Sight: Evaluation of the Deception Detection Capabilities of LLMs in Multimodal Settings},
  author={Miah, Md Messal Monem and Anika, Adrita and Shi, Xi and Huang, Ruihong},
  booktitle={Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year={2025},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/2025.acl-long.1497}
}
```
**Đóng góp:** Công trình tại ACL 2025 đánh giá toàn diện năng lực phát hiện văn bản lừa dối của các mô hình ngôn ngữ lớn trên OpSpam và các bộ dữ liệu đa phương thức. Kết quả thực nghiệm chứng minh tinh chỉnh có giám sát trên LLM mã nguồn mở (đạt F1 92,24% trên OpSpam) vượt trội hoàn toàn so với prompting few-shot hay chuỗi suy luận của cả GPT-4o (74,50%).

---

## 10. High performance fake review detection using pretrained DeBERTa / Geetha et al., 2025
```bibtex
@article{geetha_2025_deberta,
  title={High performance fake review detection using pretrained DeBERTa optimized with Monarch Butterfly paradigm},
  author={Geetha, S. and Elakiya, E. and Kanmani, R. Sujithra and Das, Manas Kamal},
  journal={Scientific Reports},
  volume={15},
  pages={7445},
  year={2025},
  publisher={Nature Portfolio},
  doi={10.1038/s41598-025-89453-8}
}
```
**Đóng góp:** Nghiên cứu giải quyết bài toán phát hiện đánh giá giả trên nhiều miền sản phẩm bằng cách kết hợp bộ mã hóa DeBERTa với thuật toán tối ưu siêu tham số Monarch Butterfly và kiểm định độ bền vững trước nhiễu đối kháng FGSM. Kết quả trên Scientific Reports đạt 91,0% độ chính xác trên OpSpam và khẳng định ưu thế của cơ chế chú ý tách biệt vị trí trong DeBERTa.

---

## 11. Multimodal Detection of Fake Reviews Using BERT and ResNet-50 / Veluru et al., 2025
```bibtex
@inproceedings{veluru2025multimodal,
  title={Multimodal Detection of Fake Reviews Using BERT and ResNet-50},
  author={Veluru, Suhasnadh Reddy and Erukude, Sai Teja and Marella, Viswa Chaitanya},
  booktitle={2025 International Conference on Innovative Mechanisms for Industry Applications (ICIMIA)},
  year={2025},
  organization={IEEE},
  doi={10.1109/ICIMIA67127.2025.11200892}
}
```
**Đóng góp:** Công trình kết hợp BERT cho nhánh văn bản và ResNet-50 cho nhánh hình ảnh nhằm phát hiện đánh giá giả trên nền tảng thương mại điện tử, đạt cải thiện so với chỉ dùng một phương thức khi sàn cung cấp đầy đủ dữ liệu ảnh.

---

## 12. ReviewGuard: Enhancing Deficient Peer Review Detection via LLM-Driven Data Augmentation / Zhang et al., 2025
```bibtex
@inproceedings{zhang2025reviewguard,
  title={ReviewGuard: Enhancing Deficient Peer Review Detection via LLM-Driven Data Augmentation},
  author={Zhang, Haoxuan and Li, Ruochi and Shrestha, Sarthak and Mamidala, Shree Harshini and Putta, Revanth and Aggarwal, Arka Krishan and Xiao, Ting and Ding, Junhua and Chen, Haihua},
  booktitle={2025 ACM/IEEE Joint Conference on Digital Libraries (JCDL)},
  year={2025},
  organization={IEEE},
  doi={10.1109/JCDL67857.2025.00032}
}
```
**Đóng góp:** Công trình năm 2025 đề xuất khung ReviewGuard sử dụng tăng cường dữ liệu bằng LLM để cải thiện phát hiện đánh giá kém chất lượng, cung cấp góc nhìn đối chiếu cho thí nghiệm tăng cường dữ liệu chiều dọc.

---

## 13. AiGen-FoodReview: A Multimodal Dataset of Machine-Generated Restaurant Reviews and Images on Social Media / Gambetti et al., 2024
```bibtex
@inproceedings{gambetti2024aigen,
  title={AiGen-FoodReview: A Multimodal Dataset of Machine-Generated Restaurant Reviews and Images on Social Media},
  author={Gambetti, Alessandro and Han, Qiwei},
  booktitle={Proceedings of the International AAAI Conference on Web and Social Media (ICWSM)},
  volume={18},
  year={2024},
  doi={10.1609/icwsm.v18i1.31437}
}
```
**Đóng góp:** Nghiên cứu xây dựng bộ dữ liệu đa phương thức gồm văn bản và ảnh đánh giá nhà hàng do AI tạo sinh nhằm kiểm chứng độ khó của bài toán nhận diện nội dung sinh tự động trong lĩnh vực ẩm thực. Công trình khẳng định sự cần thiết của tầng lọc văn bản AI chuyên biệt.

---

## 14. Bengali fake reviews: A benchmark dataset and detection system / Shahariar et al., 2024
```bibtex
@article{shahariar_2024_bengali,
  title={Bengali fake reviews: A benchmark dataset and detection system},
  author={Shahariar, G M and Shawon, Md. Tanvir Rouf and Shah, Faisal Muhammad and Alam, Mohammad Shafiul and Mahbub, Md. Shahriar},
  journal={Neurocomputing},
  volume={592},
  pages={127732},
  year={2024},
  publisher={Elsevier},
  doi={10.1016/j.neucom.2024.127732}
}
```
**Đóng góp:** Nghiên cứu xây dựng bộ dữ liệu kiểm chuẩn đánh giá giả mất cân bằng BFRD (9.049 mẫu) và đề xuất tổ hợp trọng số nhiều mô hình Transformer kết hợp giải thích cục bộ LIME. Cách xử lý mất cân bằng lớp và tổ hợp dự đoán của công trình là tài liệu tham khảo trực tiếp cho kỹ thuật tinh chỉnh ngưỡng và giải thích kết quả trong đồ án.

---

## 15. Fake review detection using transformer-based enhanced LSTM and RoBERTa / Mohawesh et al., 2024
```bibtex
@article{mohawesh_2024_roberta_lstm,
  title={Fake review detection using transformer-based enhanced LSTM and RoBERTa},
  author={Mohawesh, Rami and Salameh, Haythem Bany and Jararweh, Yaser and Alkhalaileh, Mohannad and Maqsood, Sumbal},
  journal={International Journal of Cognitive Computing in Engineering},
  volume={5},
  pages={250--258},
  year={2024},
  publisher={Elsevier},
  doi={10.1016/j.ijcce.2024.06.001}
}
```
**Đóng góp:** Công trình đề xuất kiến trúc lai kết hợp RoBERTa và mạng LSTM tăng cường kèm công cụ giải thích SHAP để phát hiện đánh giá giả trên OpSpam và Deception. Dù đạt F1 95,36% trên chia ngẫu nhiên 80/20, nghiên cứu này cũng giúp đồ án chỉ ra khoảng trống quan trọng về rò rỉ tên khách sạn khi không tách tập theo thực thể.

---

## 16. Finding fake reviews in e-commerce platforms by using hybrid algorithms / Periasamy et al., 2024
```bibtex
@article{periasamy2024finding,
  title={Finding fake reviews in e-commerce platforms by using hybrid algorithms},
  author={Periasamy, Mathivanan and Mahadevan, Rohith and Lakshmi S, Bagiya and Raman, Raja CSP and Kumar S, Hasan and Jessiman, Jasper},
  journal={arXiv preprint arXiv:2404.06339},
  year={2024},
  doi={10.48550/arXiv.2404.06339}
}
```
**Đóng góp:** Nghiên cứu kết hợp nhiều thuật toán học máy lai để phát hiện đánh giá giả trên sàn thương mại điện tử, cho thấy ưu thế của việc kết hợp đa đặc trưng văn bản và mô hình tổ hợp so với bộ phân loại đơn lẻ.

---

## 17. Generative AI Are More Truth-Biased Than Humans: A Replication and Extension of Core Truth-Default Theory Principles / Markowitz et al., 2024
```bibtex
@article{markowitz2024generative,
  title={Generative AI Are More Truth-Biased Than Humans: A Replication and Extension of Core Truth-Default Theory Principles},
  author={Markowitz, David M and Hancock, Jeffrey T},
  journal={Journal of Language and Social Psychology},
  volume={43},
  number={2},
  pages={261--267},
  year={2024},
  publisher={SAGE Publications},
  doi={10.1177/0261927X231220404}
}
```
**Đóng góp:** Nghiên cứu tâm lý ngôn ngữ trên tạp chí Q1 chứng minh các mô hình ngôn ngữ lớn ở chế độ zero-shot (GPT-3.5, GPT-4) có thiên lệch tin tưởng quá mức (Truth-Bias tới 99,36%), khiến độ chính xác phát hiện lừa dối rất thấp. Kết quả là căn cứ trực tiếp để đồ án chọn tinh chỉnh có giám sát rsLoRA thay vì prompting.

---

## 18. Hypothesis Generation with Large Language Models / Zhou et al., 2024
```bibtex
@inproceedings{zhou-etal-2024-hypothesis,
  title={Hypothesis Generation with Large Language Models},
  author={Zhou, Yangqiaoyu and Liu, Haokun and Srivastava, Tejes and Mei, Hongyuan and Tan, Chenhao},
  booktitle={Proceedings of the 1st Workshop on NLP for Science (NLP4Science)},
  pages={117--139},
  year={2024},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/2024.nlp4science-1.10}
}
```
**Đóng góp:** Công trình tại EMNLP 2024 đề xuất khung HypoGeniC dùng LLM tự động sinh và kiểm chứng giả thuyết ngôn ngữ trên bộ đánh giá lừa dối của Ott và Li. Nghiên cứu cho thấy tiềm năng giải thích ngoài phân phối nhưng cũng chỉ rõ hạn chế về hiệu năng in-distribution và chi phí suy luận so với tinh chỉnh.

---

## 19. Qwen2.5 Technical Report / Qwen Team, 2024 (Preprint arXiv)
```bibtex
@article{qwen_2024_technical,
  title={Qwen2.5 Technical Report},
  author={{Qwen Team}},
  journal={arXiv preprint arXiv:2412.15115},
  year={2024},
  note={Preprint chua qua binh duyet tap chi, bao cao ky thuat chinh thuc cua nhom tac gia}
}
```
**Đóng góp:** Báo cáo kỹ thuật (preprint arXiv) giới thiệu họ mô hình ngôn ngữ lớn mã nguồn mở Qwen2.5 tiền huấn luyện trên 18 nghìn tỷ token với cải tiến mạnh về lập luận và hiểu ngữ cảnh sâu. Phiên bản Qwen2.5-3B-Instruct được chọn làm xương sống chính cho hệ thống Primary SYS-05 (Hướng 2) của đồ án nhờ cân bằng tối ưu giữa độ chính xác và ràng buộc GPU Kaggle T4.

---

## 20. A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA / Kalajdzievski, 2023 (Preprint arXiv)
```bibtex
@article{kalajdzievski_2023_rslora,
  title={A Rank Stabilization Scaling Factor for Fine-Tuning with {LoRA}},
  author={Kalajdzievski, Damjan},
  journal={arXiv preprint arXiv:2312.03732},
  year={2023},
  note={Preprint arXiv co anh huong lon, duoc tich hop chinh thuc vao thu vien PEFT}
}
```
**Đóng góp:** Nghiên cứu (preprint arXiv, đã tích hợp vào thư viện PEFT) chứng minh hệ số chia alpha/r của LoRA truyền thống làm suy giảm gradient khi tăng hạng r, và đề xuất hệ số ổn định hạng alpha/sqrt(r) (rsLoRA). Kỹ thuật này được áp dụng trực tiếp để tinh chỉnh Qwen2.5-3B trong đồ án, giúp mô hình hội tụ ổn định trên tập huấn luyện cỡ vừa.

---

## 21. AugGPT: Leveraging ChatGPT for Text Data Augmentation / Dai et al., 2023 (Preprint arXiv)
```bibtex
@article{dai_2023_auggpt,
  title={{AugGPT}: Leveraging {ChatGPT} for Text Data Augmentation},
  author={Dai, Haixing and Liu, Zhengliang and Liao, Wenxiong and Huang, Xiaoke and Cao, Yihan and Wu, Zihao and Zhao, Lin and Xu, Shaochen and Liu, Wei and Liu, Ninghao and Li, Sheng and Zhu, Dajiang and Cai, Hongmin and Sun, Lichao and Li, Quanzheng and Shen, Dinggang and Liu, Tianming and Li, Xiang},
  journal={arXiv preprint arXiv:2302.13007},
  year={2023},
  note={Preprint arXiv, duoc dung lam co so thiet ke ranh gioi cong G2 cho chieu doc}
}
```
**Đóng góp:** Nghiên cứu (preprint arXiv) đề xuất dùng mô hình ngôn ngữ lớn diễn đạt lại từng câu huấn luyện giữ nguyên nhãn để tăng độ đa dạng từ vựng cho các tập phân loại cỡ nhỏ. Đồ án sử dụng công trình này làm cơ sở cảnh báo rò rỉ văn phong máy khi thiết kế cổng kiểm định G2 (cấm tăng cường bằng LLM ở Tầng 1).

---

## 22. Combat AI With AI: Counteract Machine-Generated Fake Restaurant Reviews on Social Media / Gambetti et al., 2023
```bibtex
@article{gambetti2023combat,
  title={Combat AI With AI: Counteract Machine-Generated Fake Restaurant Reviews on Social Media},
  author={Gambetti, Alessandro and Han, Qiwei},
  journal={arXiv preprint arXiv:2302.07731},
  year={2023},
  doi={10.48550/arXiv.2302.07731}
}
```
**Đóng góp:** Nghiên cứu phân tích mối đe dọa của đánh giá nhà hàng giả do mô hình sinh tạo ra trên mạng xã hội và đề xuất bộ phân loại dựa trên Transformer để phát hiện văn bản máy. Kết quả cho thấy các mô hình học sâu tiền huấn luyện vượt trội rõ rệt phương pháp thủ công.

---

## 23. Data Fusion for Better Fake Reviews Detection / Melleng et al., 2023
```bibtex
@inproceedings{melleng_2023_fusion,
  title={Data Fusion for Better Fake Reviews Detection},
  author={Melleng, Alimuddin and Jurek-Loughrey, Anna and Deepak, P.},
  booktitle={Proceedings of the 14th International Conference on Recent Advances in Natural Language Processing (RANLP 2023)},
  pages={730--738},
  year={2023},
  doi={10.26615/978-954-452-092-2_079}
}
```
**Đóng góp:** Nghiên cứu đề xuất cơ chế hợp nhất muộn (Late Fusion Stacking) trên 8 góc nhìn biểu diễn văn bản đóng băng từ RoBERTa-large (tài liệu, cụm danh từ, cảm xúc và n-gram) qua 5 mạng học sâu cơ sở. Phương pháp thuần văn bản đạt F1 0,891 trên bộ khách sạn Ott và 0,864 trên nhà hàng, chứng minh giá trị của hợp nhất đa góc nhìn mà không phụ thuộc siêu dữ liệu sàn.

---

## 24. DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing / He et al., 2023
```bibtex
@inproceedings{he2023debertav3,
  title={DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing},
  author={He, Pengcheng and Gao, Jianfeng and Chen, Weizhu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2023},
  doi={10.48550/arXiv.2111.09543}
}
```
**Đóng góp:** Công trình kinh điển về kiến trúc cải tiến DeBERTaV3 sử dụng tiền huấn luyện kiểu ELECTRA kèm chia sẻ embedding tách biệt gradient (GDES), giúp nâng mạnh hiệu năng hiểu ngữ cảnh trên nhiều tác vụ phân loại văn bản. Đây là backbone chính cho Tầng 1 và ứng viên SOTA Tầng 2 của đồ án.

---

## 25. DetectGPT: Zero-Shot Machine-Generated Text Detection / Mitchell et al., 2023
```bibtex
@inproceedings{mitchell_2023_detectgpt,
  title={{DetectGPT}: Zero-Shot Machine-Generated Text Detection using Probability Curvature},
  author={Mitchell, Eric and Lee, Yoonho and Khazatsky, Alexander and Manning, Christopher D. and Finn, Chelsea},
  booktitle={Proceedings of the 40th International Conference on Machine Learning (ICML 2023)},
  volume={202},
  pages={24950--24962},
  year={2023},
  publisher={PMLR},
  url={https://proceedings.mlr.press/v202/mitchell23a.html}
}
```
**Đóng góp:** Công trình tại ICML 2023 phát hiện đặc tính hình học rằng văn bản do mô hình ngôn ngữ sinh có xu hướng nằm ở vùng độ cong âm của hàm log-xác suất khi áp dụng nhiễu loạn cục bộ bằng T5. DetectGPT đạt AUROC trên 0,90 ở chế độ zero-shot, đồng thời chỉ ra đánh đổi chi phí suy luận cao khi triển khai CPU thời gian ngắn.

---

## 26. Can Foundation Models Wrangle Your Data? / Narayan et al., 2022
```bibtex
@article{narayan_2022_foundation,
  title={Can Foundation Models Wrangle Your Data?},
  author={Narayan, Avanika and Chami, Ines and Orr, Laurel and Arora, Simran and R{'e}, Christopher},
  journal={Proceedings of the VLDB Endowment},
  volume={16},
  number={4},
  pages={738--746},
  year={2022},
  doi={10.14778/3574245.3574258}
}
```
**Đóng góp:** Công trình tại VLDB 2022 chứng minh các mô hình nền tảng có thể thực hiện hiệu quả các tác vụ làm sạch, điền khuyết và trích xuất thông tin phụ trợ mà không cần huấn luyện lại chuyên biệt. Bài báo là tài liệu nền cho nhóm làm giàu dữ liệu bằng mô hình nền tảng trong bài giảng DS317 và cơ sở đánh giá rủi ro rò rỉ/ảo giác.

---

## 27. Creating and Detecting Fake Reviews of Online Products / Salminen et al., 2022
```bibtex
@article{salminen_etal_2022,
  title={Creating and Detecting Fake Reviews of Online Products},
  author={Salminen, Joni and Kandpal, Chandrashekhar and Kamel, Ahmed Mohamed and Jung, Soon-gyo and Jansen, Bernard J.},
  journal={Journal of Retailing and Consumer Services},
  volume={64},
  pages={102771},
  year={2022},
  doi={10.1016/j.jretconser.2021.102771}
}
```
**Đóng góp:** Nghiên cứu xây dựng bộ dữ liệu 40.432 đánh giá sản phẩm Amazon gồm 50% văn bản người viết và 50% văn bản do GPT-2 tạo sinh, đồng thời đánh giá khả năng phân biệt bằng RoBERTa (đạt khoảng 96% độ chính xác). Đây là nguồn dữ liệu S2 chính thức cho Tầng 1 của đồ án.

---

## 28. Deceptive reviews and sentiment polarity: Effective link by exploiting BERT / Catelli et al., 2022
```bibtex
@article{catelli2022deceptive,
  title={Deceptive reviews and sentiment polarity: Effective link by exploiting BERT},
  author={Catelli, Rosario and Fujita, Hamido and De Pietro, Giuseppe and Esposito, Massimo},
  journal={Expert Systems with Applications},
  volume={209},
  pages={118290},
  year={2022},
  publisher={Elsevier},
  doi={10.1016/j.eswa.2022.118290}
}
```
**Đóng góp:** Công trình trên tạp chí Q1 Expert Systems with Applications khai thác mối liên hệ giữa cực tính cảm xúc và hành vi viết giả bằng BERT/DistilBERT bản phân biệt hoa thường (cased), đạt F1 93,98% trên OpSpam và cải thiện rõ rệt trên YelpNYC.

---

## 29. Intelligent fake reviews detection based on aspect extraction / Bathla et al., 2022
```bibtex
@article{bathla_2022_aspect,
  title={Intelligent fake reviews detection based on aspect extraction and analysis using deep learning},
  author={Bathla, Gourav and Singh, Pardeep and Singh, Rahul Kumar and Cambria, Erik and Tiwari, Rajeev},
  journal={Neural Computing and Applications},
  volume={34},
  pages={20213--20229},
  year={2022},
  publisher={Springer},
  doi={10.1007/s00521-022-07531-8}
}
```
**Đóng góp:** Nghiên cứu kết hợp trích xuất khía cạnh và cực tính cảm xúc ở mức từ với kiến trúc lai CNN-LSTM nhẹ để lọc nhiễu câu dài trong phát hiện đánh giá giả. Mô hình thuần văn bản đạt độ chính xác 95,5% trên Ott và 89,5% trên Yelp Filter, được đồ án tái lập làm đại diện họ học sâu lai gọn nhẹ ở Tầng 2.

---

## 30. CDSMOTE: Class decomposition and synthetic minority oversampling / Elyan et al., 2021
```bibtex
@article{elyan_2021_cdsmote,
  title={{CDSMOTE}: class decomposition and synthetic minority class oversampling technique for imbalanced-data classification},
  author={Elyan, Eyad and Moreno-Garcia, Carlos Francisco and Jayne, Chrisina},
  journal={Neural Computing and Applications},
  volume={33},
  pages={2839--2851},
  year={2021},
  publisher={Springer},
  doi={10.1007/s00521-020-05130-z}
}
```
**Đóng góp:** Nghiên cứu đề xuất kỹ thuật phân rã lớp kết hợp nội suy SMOTE để xử lý mất cân bằng lớp trên dữ liệu dạng bảng. Trong bối cảnh DS317, bài báo đồng thời minh họa cảnh báo quan trọng rằng sinh mẫu tổng hợp không kiểm soát có thể làm suy giảm độ ổn định phân phối (s_drift) và phản tác dụng khi dữ liệu đã cân bằng.

---

## 31. Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks / Northcutt et al., 2021
```bibtex
@inproceedings{northcutt_etal_2021,
  title={Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks},
  author={Northcutt, Curtis G. and Athalye, Anish and Mueller, Jonas},
  booktitle={Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year={2021}
}
```
**Đóng góp:** Công trình tại NeurIPS 2021 giới thiệu phương pháp Confident Learning (Cleanlab) giúp phát hiện hệ thống các mẫu nghi nhiễu nhãn trên hàng loạt bộ benchmark học máy phổ biến. Phương pháp được áp dụng trực tiếp trong bước kiểm toán chất lượng dữ liệu (CLDL) của đồ án.

---

## Phần II. Các nghiên cứu kinh điển đại diện (1996-2020)

## 32. Building a Better Lie Detector with BERT: The Difference Between Truth and Lies / Barsever et al., 2020
```bibtex
@inproceedings{barsever2020building,
  title={Building a Better Lie Detector with BERT: The Difference Between Truth and Lies},
  author={Barsever, Dan and Singh, Sameer and Neftci, Emre},
  booktitle={2020 International Joint Conference on Neural Networks (IJCNN)},
  year={2020},
  organization={IEEE},
  doi={10.1109/IJCNN48605.2020.9206937}
}
```
**Đóng góp:** Nghiên cứu áp dụng kiến trúc BERT kết hợp BiLSTM và phân tích câu bản lề (swing sentences) trên bộ OpSpam, đạt độ chính xác 93,6% và vượt các phương pháp cổ điển. Công trình gợi mở hướng giải thích lỗi theo từ loại và câu trọng yếu ở Tầng 2.

---

## 33. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter / Sanh et al., 2019
```bibtex
@article{sanh2019distilbert,
  title={DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter},
  author={Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  journal={arXiv preprint arXiv:1910.01108},
  year={2019},
  doi={10.48550/arXiv.1910.01108}
}
```
**Đóng góp:** Nghiên cứu đề xuất chưng cất tri thức BERT thành DistilBERT nhỏ gọn hơn 40% và nhanh hơn 60% trong khi giữ lại 97% năng lực hiểu ngôn ngữ. DistilBERT được sử dụng làm ứng viên Transformer nhẹ đối chứng hiệu năng trên chi phí tính toán ở Tầng 1.

---

## 34. EDA: Easy Data Augmentation for Text Classification / Wei & Zou, 2019
```bibtex
@inproceedings{wei_2019_eda,
  title={{EDA}: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks},
  author={Wei, Jason and Zou, Kai},
  booktitle={Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)},
  pages={6382--6388},
  year={2019},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/D19-1670}
}
```
**Đóng góp:** Công trình kinh điển tại EMNLP 2019 giới thiệu bốn phép biến đổi văn bản đơn giản không cần mô hình ngôn ngữ lớn (thay từ đồng nghĩa, chèn, hoán vị, xóa ngẫu nhiên) để tăng cường tập huấn luyện cỡ nhỏ. EDA cải thiện tới 3,0% độ chính xác ở cỡ mẫu 500 dòng với chi phí rất thấp và ít gây dấu vết văn phong AI hơn so với paraphrase bằng LLM.

---

## 35. Fact or Factitious? Contextualized Opinion Spam Detection / Kennedy et al., 2019
```bibtex
@inproceedings{kennedy2019fact,
  title={Fact or Factitious? Contextualized Opinion Spam Detection},
  author={Kennedy, Stefan and Walsh, Niall and Sloka, Kirils and McCarren, Andrew and Foster, Jennifer},
  booktitle={Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics: Student Research Workshop},
  pages={344--350},
  year={2019},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/P19-2048}
}
```
**Đóng góp:** Nghiên cứu tiên phong đưa biểu diễn ngữ cảnh BERT vào bài toán phát hiện đánh giá giả thuần văn bản trên OpSpam và Yelp, đạt độ chính xác tới 90,5% và mở ra công cụ mã nguồn mở LUCAS cho hướng nghiên cứu Transformer ở Tầng 2.

---

## 36. GLTR: Statistical Detection and Visualization of Generated Text / Gehrmann et al., 2019
```bibtex
@inproceedings{gehrmann_2019_gltr,
  title={{GLTR}: Statistical Detection and Visualization of Generated Text},
  author={Gehrmann, Sebastian and Strobelt, Hendrik and Rush, Alexander},
  booktitle={Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics: System Demonstrations},
  pages={111--116},
  year={2019},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/P19-3019}
}
```
**Đóng góp:** Nghiên cứu tại ACL 2019 đề xuất công cụ thống kê phân bố hạng xác suất dự đoán của từng token dưới mô hình ngôn ngữ (top-10, top-100, top-1000) để nhận diện và trực quan hóa văn bản do máy tạo sinh. GLTR nâng độ chính xác nhận diện của kiểm duyệt viên con người từ 54% lên 72% và là cơ sở thiết kế nhóm đặc trưng U3 trong đồ án.

---

## 37. Modeling Tabular Data using Conditional GAN (CTGAN) / Xu et al., 2019
```bibtex
@inproceedings{xu_2019_ctgan,
  title={Modeling Tabular Data using Conditional {GAN}},
  author={Xu, Lei and Skoularidou, Maria and Cuesta-Infante, Alfredo and Veeramachaneni, Kalyan},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS 2019)},
  volume={32},
  year={2019},
  url={https://proceedings.neurips.cc/paper/2019/hash/254ed7d2de3b23ab10936522dd547b78-Abstract.html}
}
```
**Đóng góp:** Công trình tại NeurIPS 2019 đề xuất kiến trúc CTGAN với chuẩn hóa theo chế độ phân phối và lấy mẫu có điều kiện nhằm sinh dữ liệu bảng hỗn hợp liên tục và rời rạc. Nghiên cứu được đưa vào khung phân tích lý thuyết làm giàu chiều dọc để lập luận lý do không áp dụng GAN dạng bảng cho dữ liệu đánh giá thuần văn bản.

---

## 38. Contextual Augmentation: Data Augmentation by Words with Paradigmatic Relations / Kobayashi, 2018
```bibtex
@inproceedings{kobayashi_2018_contextual,
  title={Contextual Augmentation: Data Augmentation by Words with Paradigmatic Relations},
  author={Kobayashi, Sosuke},
  booktitle={Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)},
  volume={2},
  pages={452--457},
  year={2018},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/N18-2072}
}
```
**Đóng góp:** Nghiên cứu tại NAACL 2018 đề xuất thay thế từ trong câu huấn luyện dựa trên phân bố xác suất ngữ cảnh của mô hình ngôn ngữ hai chiều có điều kiện nhãn. Phương pháp cải thiện đều trên 6 bộ phân loại văn bản, đồng thời nhắc nhở nguy cơ khuếch đại lối tắt từ vựng nếu không có cổng kiểm định G1 và G2.

---

## 39. Improving Neural Machine Translation Models with Monolingual Data / Sennrich et al., 2016
```bibtex
@inproceedings{sennrich_2016_backtranslation,
  title={Improving Neural Machine Translation Models with Monolingual Data},
  author={Sennrich, Rico and Haddow, Barry and Birch, Alexandra},
  booktitle={Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={86--96},
  year={2016},
  publisher={Association for Computational Linguistics},
  doi={10.18653/v1/P16-1009}
}
```
**Đóng góp:** Công trình kinh điển tại ACL 2016 đặt nền móng cho kỹ thuật dịch ngược (back-translation) nhằm sinh biến thể câu giữ nguyên ngữ nghĩa từ dữ liệu đơn ngữ. Kỹ thuật này được xem xét làm ứng viên tăng cường dữ liệu chiều dọc cho tập OpSpam cỡ nhỏ dưới điều kiện kiểm định chặt bằng cổng G2 để tránh làm tăng xác suất văn bản máy.

---

## 40. Collective Opinion Spam Detection: Bridging Review Networks and Metadata / Rayana & Akoglu, 2015
```bibtex
@inproceedings{rayana_2015_speagle,
  title={Collective Opinion Spam Detection: Bridging Review Networks and Metadata},
  author={Rayana, Shebuti and Akoglu, Leman},
  booktitle={Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2015)},
  pages={985--994},
  year={2015},
  publisher={ACM},
  doi={10.1145/2783258.2783370}
}
```
**Đóng góp:** Công trình kinh điển tại KDD 2015 giới thiệu khung SpEagle kết hợp đặc trưng ngôn ngữ, siêu dữ liệu hành vi và lan truyền niềm tin trên đồ thị đánh giá Yelp quy mô tới 608 nghìn mẫu. Nghiên cứu giúp đồ án phân tách rõ các tín hiệu hành vi độc quyền của sàn khỏi nhóm đặc trưng thuần văn bản có thể áp dụng trên OpSpam và Deception.

---

## 41. Towards a General Rule for Identifying Deceptive Opinion Spam / Li et al., 2014
```bibtex
@inproceedings{li-etal-2014-towards,
  title={Towards a General Rule for Identifying Deceptive Opinion Spam},
  author={Li, Jiwei and Ott, Myle and Cardie, Claire and Hovy, Eduard},
  booktitle={Proceedings of the 52nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={1566--1576},
  year={2014},
  address={Baltimore, Maryland},
  publisher={Association for Computational Linguistics},
  doi={10.3115/v1/P14-1147},
  url={https://aclanthology.org/P14-1147/}
}
```
**Đóng góp:** Công trình tại ACL 2014 mở rộng bài toán phát hiện đánh giá giả sang ba lĩnh vực (khách sạn, nhà hàng, bác sĩ) và ba nhóm người viết (khách hàng, nhân viên, cộng tác viên). Nghiên cứu chứng minh hiệu năng mô hình suy giảm mạnh khi chuyển miền và cung cấp bộ chuẩn Deception (S1b) để đồ án kiểm định độc lập khả năng tổng quát hóa.

---

## 42. Negative Deceptive Opinion Spam / Ott et al., 2013
```bibtex
@inproceedings{ott-etal-2013-negative,
  title={Negative Deceptive Opinion Spam},
  author={Ott, Myle and Cardie, Claire and Hancock, Jeffrey T.},
  booktitle={Proceedings of the 2013 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies},
  pages={497--501},
  year={2013},
  address={Atlanta, Georgia},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/N13-1053/}
}
```
**Đóng góp:** Nghiên cứu mở rộng bộ OpSpam thêm 800 đánh giá khách sạn tiêu cực cân bằng thật/giả, hoàn thiện bộ chuẩn OpSpam v1.4 gồm 1.600 mẫu trên 20 khách sạn Chicago. Công trình chỉ ra sự khác biệt đáng kể về độ dài và sắc thái cảm xúc giữa đánh giá giả tích cực và tiêu cực.

---

## 43. Finding Deceptive Opinion Spam by Any Stretch of the Imagination / Ott et al., 2011
```bibtex
@inproceedings{ott-etal-2011-finding,
  title={Finding Deceptive Opinion Spam by Any Stretch of the Imagination},
  author={Ott, Myle and Choi, Yejin and Cardie, Claire and Hancock, Jeffrey T.},
  booktitle={Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies},
  pages={309--319},
  year={2011},
  address={Portland, Oregon, USA},
  publisher={Association for Computational Linguistics},
  url={https://aclanthology.org/P11-1032/}
}
```
**Đóng góp:** Công trình kinh điển tại ACL 2011 xây dựng bộ dữ liệu chuẩn vàng đầu tiên cho đánh giá khách sạn giả tích cực (OpSpam) và chứng minh kết hợp đặc trưng n-gram với tâm lý ngôn ngữ (LIWC) đạt độ chính xác 89,8%, vượt xa khả năng nhận diện của con người (61,9%). Đây là nguồn benchmark S1a cốt lõi ở Tầng 2 của đồ án.

---

## 44. Isolation Forest / Liu, Ting & Zhou, 2008
```bibtex
@inproceedings{liu_2008_isolation_forest,
  title={Isolation Forest},
  author={Liu, Fei Tony and Ting, Kai Ming and Zhou, Zhi-Hua},
  booktitle={2008 Eighth IEEE International Conference on Data Mining (ICDM 2008)},
  pages={413--422},
  year={2008},
  publisher={IEEE},
  doi={10.1109/ICDM.2008.17}
}
```
**Đóng góp:** Công trình kinh điển tại IEEE ICDM 2008 đề xuất thuật toán Isolation Forest cô lập điểm bất thường thay vì mô hình hóa vùng bình thường, đạt độ phức tạp thời gian tuyến tính O(n) và bộ nhớ thấp. Thuật toán được sử dụng trực tiếp ở Bước 5 của đồ án để tính điểm ngoại lai không giám sát OOF trong nhóm đặc trưng E_Nhóm.

---

## 45. Opinion Spam and Analysis / Jindal & Liu, 2008
```bibtex
@inproceedings{jindal_2008_opinion_spam,
  title={Opinion Spam and Analysis},
  author={Jindal, Nitin and Liu, Bing},
  booktitle={Proceedings of the 2008 International Conference on Web Search and Data Mining (WSDM 2008)},
  pages={219--230},
  year={2008},
  publisher={ACM},
  doi={10.1145/1341531.1341560}
}
```
**Đóng góp:** Công trình đặt nền móng cho lĩnh vực phát hiện đánh giá giả trên thương mại điện tử, phân loại rõ ba nhóm gian lận trên tập 5,8 triệu đánh giá Amazon. Kết quả đạt AUC 0,987 cho nhóm trùng lặp và mở ra hướng khai thác độ tương đồng văn bản giữa các đánh giá trong tiền xử lý và làm giàu dữ liệu.

---

## 46. Beyond Accuracy: What Data Quality Means to Data Consumers / Wang et al., 1996
```bibtex
@article{wang_strong_1996,
  title={Beyond Accuracy: What Data Quality Means to Data Consumers},
  author={Wang, Richard Y. and Strong, Diane M.},
  journal={Journal of Management Information Systems},
  volume={12},
  number={4},
  pages={5--33},
  year={1996},
  doi={10.1080/07421222.1996.11518099}
}
```
**Đóng góp:** Nghiên cứu nền tảng trong hệ thống thông tin định nghĩa khung đa chiều về chất lượng dữ liệu dưới góc nhìn người tiêu dùng dữ liệu (đầy đủ, chính xác, nhất quán, hợp lệ, kịp thời). Đây là cơ sở lý thuyết cho bộ 6 khía cạnh CLDL ở Bước 4 của đồ án.

---
