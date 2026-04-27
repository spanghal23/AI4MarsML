# Final Report: Semantic Segmentation Model for Mars Rover Navigation

**CS 7641 - Machine Learning | Group 6 | Spring 2026**

---

## 1. Introduction / Background


### 1.1 Literature Review


## 2. Problem Definition


## 3. Methods


## 4. Results and Discussion

- Visualizations
- Quantitative Metrics
- Analysis of 3+ Algorithms/Models
- Comparison of 3+ Algorithms/Models
- Next Steps


## 5. References


[1] R. M. Swan et al., "AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars," 2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW), Nashville, TN, USA, 2021, pp. 1982-1991, doi: 10.1109/CVPRW53098.2021.00226.

[2] J. L. Callas, "Mars Exploration Rover Spirit end of mission report," Jet Propulsion Laboratory, National Aeronautics and Space Administration, Pasadena, CA. V2, 2015, doi: 10.2014/45471.

[3] A. Rankin, N. Patel, E. Graser, J. -K. F. Wang and K. Rink, "Assessing Mars Curiosity Rover Wheel Damage," 2022 IEEE Aerospace Conference (AERO), Big Sky, MT, USA, 2022, pp. 1-19, doi: 10.1109/AERO53065.2022.9843634.

[4] R. Swan, M. Onoand D. Atha, “AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars”. IEEE, Oct. 22, 2022. doi: 10.5281/zenodo.15995036.

[5] J. Zhang, L. Lin, Z. Fan, W. Wang and J. Liu, "S^5Mars: Semi-Supervised Learning for Mars Semantic Segmentation," arXiv preprint arXiv:2207.01200, 2022. doi: 10.48550/arXiv.2207.01200.

[6] Meibao Yao, Haiqiang Liu, Xueming Xiao, "MarsScapes, a Panorama Dataset for Mars Terrain Understanding", IEEE Dataport, March 15, 2023, doi:10.21227/1rsx-eg73.

[7] L. Gerdes et al., "BASEPROD: The Bardenas Semi-Desert Planetary Rover Dataset," Scientific Data, vol. 11, no. 1, p. 1054, Sep. 2024, doi: 10.1038/s41597-024-03881-1.

[8] A. Zadaianchuk, M. Kleindessner, Y. Zhu, F. Locatello, and T. Brox, “Unsupervised semantic segmentation with self-supervised object-centric representations,” arXiv, Jul. 2022, doi:10.48550/arXiv.2207.05027.

[9] M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, L. Khalidov, P. Fernández, D. Haziza, F. Massa, O. LeCun, and others, “DINOv2: Learning robust visual features without supervision,” *arXiv preprint arXiv:2304.07193*, 2023.


## 6. Gantt Chart

[GANTT CHART](https://docs.google.com/spreadsheets/d/1EfhlmV8r-KDdVRH3xDKK7vBTnsVf715w/edit?usp=sharing&ouid=105544080046918198198&rtpof=true&sd=true)

## 7. Contribution Table 

| Name     | Midterm Contributions                                                                                                                                                                                                                                                                                                                            |
|----------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Harrison | Earth DataSet acquisition, Data Preprocessing (`data_preprocess.py`), Self-Supervised Dino V2 retraining architecture (`Encoder.py` and `trainer.py`), Methods section (self-supervised and data pre-processing), Next steps section.                                                                                                            | 
| Trisha   | Self-Supervised Dino V2 retraining, planning, implementation, and fine-tuning on PACE, Analysis of Supervised Methods section                                                                                                                                                                                                                    |
| Noah     | Built architecture to facilitate feature extraction of all BASEPROD images on PACE (`extract_all.py`). Ran silhouette score and elbow curve analysis for k=2-10 across the full set of features. Implemented faiss GPU K-Means to accelerate full dataset labeling and generation of pseudo-masks, t-SNE visualizations, and segmentation grids. |
| Steven   | Restructured data preprocessing code (`data_preprocess.py`), built small-scale validation of feature extraction workflow (`notebooks/Encoder.ipynb`), report preparation/proofing                                                                                                                                                                |
| Sameer   | Mars DataSet Data discovery, built data loading architecture for GPU workflow and assisted with portions of preprocessing for unsupervised portion, PACE usage research                                                                                                                                                                          |

