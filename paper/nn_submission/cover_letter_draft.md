# Cover Letter Draft

Dear Editors,

We submit "FedGeo: Client Neural Representation Geometry for Robust and Reliable Federated Visual Learning" as an Article for consideration in Neural Networks. We believe the manuscript is most closely aligned with the Learning Systems scope.

This manuscript presents FedGeo, a neural representation geometry framework for robust and reliable federated visual learning under client heterogeneity. Rather than optimizing only average accuracy, FedGeo focuses on the failure mode where average performance hides update conflict, negative transfer, and poor worst-client reliability. The key idea is to represent each client by class-conditional neural signatures, including prototypes, variances, feature radii, uncertainty statistics, class counts, and label histograms, and to use the resulting geometry as a reusable object for diagnosis, sparse training-time control, and downstream reliability validation.

The main evidence shows that client neural geometry predicts update conflict and worst-client risk, and that geometry-aware sparse control reduces worst-client failure under active communication constraints. On PACS with unfrozen ResNet18, 10 federated rounds, and active sparse communication, the ten-seed core comparison reduces worst-client risk and update conflict in all ten paired seeds while using about one third of active coordinates. OfficeCaltech provides a second ten-seed domain-shift support row, and a frozen CLIP ViT-B/16 audit shows that the geometry signal remains diagnostic in a strong visual representation space.

We position FedGeo as a reliability-oriented neural learning interface complementary to strong baselines such as FedBN. FedRisk is included as downstream reliability validation: it consumes frozen FedGeo geometry plus raw logits and features to test whether the same geometry object can help allocate conformal reliability repair, with prediction-set-size costs explicitly reported.

We believe this focus on neural representation geometry, robustness, sparse control, and worst-client reliability fits the scope of Neural Networks.

All authors have approved this submission. The manuscript is original work and is not under consideration for publication elsewhere.

Sincerely,

Leyuan Zhang and Yang Long
