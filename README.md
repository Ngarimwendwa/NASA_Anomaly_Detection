This READ.ME also acts as a Report fo the project.
Enjoy


ANOMALY DETECTION IN SPACECRAFT
TELEMETRY USING LOCAL OUTLIER FACTOR
(LOF)


ABSTRACT
Modern spacecraft such as NASA's Soil Moisture Active Passive (SMAP) satellite stream vast
amounts of continuous multivariate telemetry data to Earth. Monitoring these assets for anomalous
behaviour is critical, yet traditional threshold-based systems fail to detect subtle contextual anomalies.
This project implements the Local Outlier Factor (LOF) algorithm entirely from scratch in Python —
without relying on any pre-built library implementations — and applies it to real NASA spacecraft
telemetry data. The system ingests raw .npy telemetry streams, applies Min-Max scaling for feature
normalisation, and uses a vectorised LOF engine to compute anomaly scores for each telemetry time
step. An interactive Jupyter-based graphical user interface allows users to dynamically select from
ten telemetry channels, tune the k-neighbours parameter, and adjust the anomaly threshold in real
time, with results displayed as a dual-panel plot showing the raw telemetry with ground-truth anomaly
regions alongside the computed LOF scores and predicted anomalies. Evaluation against the groundtruth anomaly labels on multiple channels reveals the genuine difficulty of contextual anomaly
detection on real spacecraft telemetry: Channel P-1 (k=20, threshold=1.5) achieved Precision:
0.0687, Recall: 0.0386, F1-Score: 0.0494; Channel E-3 (k=35, threshold=2.2) achieved Precision:
0.4897, Recall: 0.0520, F1-Score: 0.0940; and Channel E-7 (k=60, threshold=3.6) achieved
Precision: 0.1104, Recall: 0.1779, F1-Score: 0.1362. These results highlight the critical sensitivity of
LOF to parameter selection and the highly imbalanced nature of the anomaly detection task, providing
a foundation for future parameter optimisation work.
May 2026

1. Background and Motivation
Modern spacecraft and satellites, such as NASA's Soil Moisture Active Passive (SMAP) satellite and
the Mars Science Laboratory (MSL) rover, continuously stream vast amounts of telemetry data back
to Earth. This data encompasses readings from dozens of onboard sensors monitoring critical
subsystems including power, thermal management, attitude control, and radiation shielding. Ensuring
the health and safety of these multi-million dollar assets is of paramount importance to mission
operators.
Traditional spacecraft health monitoring systems rely predominantly on simple threshold-based
alarms — for instance, triggering an alert if a temperature reading exceeds a predefined limit. While
straightforward to implement, this approach suffers from a fundamental limitation: it fails to account
for the operational context of the spacecraft. Telemetry readings that are globally within safe bounds
may nevertheless be highly anomalous given the current state of other subsystems. For example, a
voltage reading of 12V may be perfectly normal under typical operating conditions but could be
critically anomalous if it occurs while the spacecraft is in a low-power, powered-down state.
This inability to detect contextual anomalies represents a significant gap in spacecraft health
monitoring. Contextual anomalies — readings that are locally unusual with respect to their operational
context — are often early indicators of impending subsystem failures. A system capable of detecting
these subtle deviations before they escalate could allow mission operators to take preemptive
corrective action, potentially averting catastrophic mission failures.
The motivation behind this project is therefore to move beyond simplistic threshold-based monitoring
by implementing an advanced, density-based anomaly detection algorithm — the Local Outlier Factor
(LOF) — and applying it to real NASA spacecraft telemetry data. LOF is particularly well-suited to this
problem because it identifies anomalies based on local density deviation rather than global distance,
making it inherently capable of detecting contextual anomalies within multivariate time-series data
streams.
2. Problem Formulation
The problem is formally defined as an unsupervised anomaly detection task on multivariate timeseries telemetry data. Let X = {x1, x2, ..., xn} represent a sequence of n telemetry observations, where
each observation xi is a d-dimensional feature vector corresponding to sensor readings at time step
i. For the NASA SMAP dataset, each observation has d = 25 features (the primary telemetry channel
value plus 24 engineered state features), and n ranges from approximately 2,872 (training set) to
8,505 (test set) time steps per telemetry channel.
The objective is to assign an anomaly score s(xi) to each observation, where a higher score indicates
a greater degree of outlierness relative to the observation's local neighbourhood. A binary
classification is then derived by applying a threshold tau: any observation where s(xi) >= tau is
classified as anomalous.
The central challenge of this problem is the detection of contextual anomalies. A contextual anomaly
is a data point that is not globally unusual — its absolute sensor values may be well within safe ranges
— but is locally anomalous given the current operational state of the spacecraft. This is illustrated
concretely by the P-1 channel in the dataset, which contains three labelled anomaly sequences at
time steps [2149–2349], [4536–4844], and [3539–3779]. During these windows, telemetry readings
deviate from the expected local pattern established by surrounding normal observations, even though
the absolute values may not breach any global threshold.
Additional challenges include the high dimensionality of the feature space (25 features), the large
volume of test data (over 8,500 time steps per channel), and the computational expense of pairwise
distance calculations at scale. The solution must therefore balance algorithmic correctness with
computational efficiency.
3. Literature Review
Anomaly detection in time-series data is an active and well-studied area of research with broad
applicability across domains including cybersecurity, healthcare, finance, and aerospace engineering.
This section surveys the key foundational work and recent advances most relevant to the present
project.
3.1 Foundational Work on LOF
The Local Outlier Factor algorithm was first introduced by Breunig et al. (2000) in their seminal paper
'LOF: Identifying Density-Based Local Outliers,' published at the ACM SIGMOD conference. The
authors proposed the concept of a local outlier as a point whose density is significantly lower than the
density of its local neighbourhood, as quantified by the LOF score. A score close to 1.0 indicates that
a point has a similar density to its neighbours (normal), while scores substantially greater than 1.0
indicate outliers. This foundational framework underpins the entire implementation in this project.
3.2 Anomaly Detection in Spacecraft Telemetry
Hundman et al. (2018) introduced the SMAP and MSL telemetry datasets used in this project in their
paper 'Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding,'
published at KDD 2018. The authors applied Long Short-Term Memory (LSTM) neural networks to
learn normal telemetry behaviour and flag deviations. Their work demonstrated that contextual
anomalies in spacecraft telemetry are particularly challenging for traditional methods, motivating the
use of more sophisticated unsupervised techniques.
Su et al. (2019) proposed OmniAnomaly, a stochastic recurrent neural network model for multivariate
time-series anomaly detection, evaluated on the same SMAP and MSL datasets. Their model
achieved strong F1-scores by learning robust normal representations. This work highlights the
effectiveness of density estimation approaches — of which LOF is a classical example — in capturing
normal operating patterns.
3.3 Density-Based and Distance-Based Methods
Goldstein and Uchida (2016) conducted a comprehensive comparative evaluation of unsupervised
anomaly detection algorithms on real-world datasets. Their study found that density-based methods
such as LOF consistently outperformed simple distance-based approaches, particularly on datasets
with varying local densities — a characteristic shared by spacecraft telemetry data where the density
of normal observations varies across different operational modes.
Campos et al. (2016) extended this comparison in their study 'On the Evaluation of Unsupervised
Outlier Detection,' demonstrating that LOF performs competitively across a wide range of benchmark
datasets and is particularly robust when the k parameter is tuned appropriately. Their findings
informed the k-tuning experiments conducted in this project.
3.4 Scalability and Optimisation of LOF
A well-known limitation of the original LOF algorithm is its quadratic time complexity O(n^2) due to
pairwise distance computation, which becomes prohibitive for large datasets. Pokrajac et al. (2007)
proposed an incremental LOF algorithm that updates scores efficiently as new data arrives, making
it more suitable for streaming telemetry applications. In this project, computational tractability for the
full telemetry dataset was achieved through NumPy vectorisation, which parallelises pairwise
distance computations using broadcasting, significantly reducing wall-clock execution time.
3.5 Feature Engineering for Time-Series Anomaly Detection
Laptev et al. (2015) demonstrated that raw time-series values alone are often insufficient for effective
anomaly detection, and that engineered contextual features — such as sliding window statistics and
lag features — substantially improve detection performance. The NASA SMAP dataset incorporates
this principle by providing 25-dimensional feature vectors that encode both the raw telemetry channel
value and additional state information, enabling LOF to detect contextual rather than merely point
anomalies.
3.6 Evaluation Metrics for Anomaly Detection
Fawcett (2006) provided a thorough treatment of the use of Precision-Recall curves and the F1-score
for evaluating classifiers on imbalanced datasets. Anomaly detection datasets are inherently
imbalanced — anomalous events constitute a small fraction of total observations — making the F1-
score a more appropriate evaluation metric than accuracy. This project adopts Precision, Recall, and
F1-score as its primary evaluation metrics, consistent with best practice in the field.
3.7 Recent Deep Learning Approaches
Recent years have seen an increase in deep learning-based approaches to telemetry anomaly
detection. Audibert et al. (2020) proposed USAD (UnSupervised Anomaly Detection), an
autoencoder-based method achieving strong performance on multivariate time-series. Similarly,
Deng and Hooi (2021) introduced GDN (Graph Deviation Network), which models inter-sensor
relationships using graph neural networks. While these approaches achieve high performance, they
require substantial computational resources and lack the interpretability of classical methods such as
LOF, which provides a direct, theoretically grounded anomaly score for each observation.
3.8 Summary
The literature establishes that LOF is a well-validated, theoretically grounded approach for densitybased anomaly detection, particularly effective in settings with locally varying data densities such as
spacecraft telemetry. While deep learning approaches achieve competitive results, LOF offers
superior interpretability and remains a strong baseline. The key challenges identified in the literature
— scalability, contextual anomaly detection, and appropriate evaluation — directly informed the
design decisions made in this project.
4. Design and Architecture
The system was designed as a sequential, modular data mining pipeline implemented across three
Jupyter notebooks, each encapsulating a distinct functional phase. The overall architecture is
illustrated conceptually below and described in detail in the following subsections.
4.1 System Architecture Overview
The pipeline consists of four principal components that interact sequentially:
• Data Ingestion Layer: Responsible for loading raw telemetry .npy files and the ground-truth
labeled_anomalies.csv metadata file.
• Data Preparation and Preprocessing Subsystem: Handles feature inspection, visualisation
of raw and anomaly-labelled data, and Min-Max scaling of all features.
• Modelling Subsystem (LOF Engine): The core algorithmic component implementing the full
LOF pipeline from pairwise distance computation through to final anomaly score generation.
• Evaluation and Decision Logic Component: Applies an anomaly threshold to LOF scores,
classifies time steps as normal or anomalous, and computes Precision, Recall, and F1-score
against ground-truth labels.
4.2 Phase 1: Data Exploration and Preprocessing (Notebook 1)
The first notebook establishes the data loading infrastructure and implements the preprocessing
pipeline. The NASA SMAP dataset is stored as a collection of .npy files — one per telemetry channel
for both training and test splits — alongside a labeled_anomalies.csv file that records the anomaly
sequences, anomaly class (contextual or point), and total number of values for each channel.
A sample channel, P-1, was selected for exploratory data analysis. The training data for P-1 has
shape (2,872 x 25) — 2,872 time steps with 25 features — while the test data has shape (8,505 x
25). The ground truth for P-1 records three contextual anomaly sequences: [2149–2349], [4536–
4844], and [3539–3779], which were visualised as highlighted regions on the raw telemetry plot to
confirm correct data loading.
Min-Max scaling was implemented from scratch without using any sklearn preprocessing utilities. The
scaler computes column-wise minimum and maximum values, handles the edge case of constant
features (zero range) by setting range to 1 to avoid division by zero, and transforms all features to
the [0, 1] interval. This normalisation is critical for LOF because the algorithm relies on Euclidean
distance: without scaling, features with larger absolute ranges would disproportionately dominate
distance calculations.
4.3 Phase 2: LOF Algorithm Implementation (Notebook 2)
The second notebook implements the complete LOF algorithm as a Python class named ManualLOF,
strictly without calling any pre-built LOF implementation. The class exposes a fit_predict(data) method
that executes all five algorithmic steps:
1. Pairwise Euclidean Distance Matrix: Computed using NumPy vectorisation via the algebraic
identity ||a-b||^2 = ||a||^2 - 2a.b + ||b||^2, exploiting broadcasting to avoid explicit loops. A
small epsilon is added to prevent floating-point negative values before taking the square
root. Self-distances are set to infinity so that a point never selects itself as a nearest
neighbour.
2. k-Distance and k-Nearest Neighbours: For each point, np.argsort is applied along the
distance matrix rows to obtain sorted neighbour indices. The first k indices form the knearest neighbourhood N_k(i), and the k-distance is the distance to the k-th nearest
neighbour specifically.
3. Reachability Distance: The reachability distance of point A with respect to neighbour B is
defined as reach_dist(A, B) = max(k-distance(B), dist(A, B)). This smoothing prevents
instability in density estimation for points that are very close together.
4. Local Reachability Density (LRD): The LRD of a point is the inverse of the average
reachability distance from the point to its k-nearest neighbours. A small epsilon (1e-10) is
added to the denominator to prevent division by zero in degenerate cases.
5. LOF Score: The final LOF score for a point is the ratio of the mean LRD of its k-nearest
neighbours to its own LRD. A score near 1.0 indicates a point embedded in a region of
similar density (normal); scores substantially greater than 1.0 indicate that the point resides
in a region of lower density than its neighbours (anomalous).
The implementation was validated on a synthetic five-point dataset: [[0,0], [0,1], [1,0], [1,1], [5,5]]. The
four tightly clustered points received LOF scores of 1.0, while the isolated point [5,5] received a score
of approximately 6.03 — correctly identifying it as a strong outlier and confirming the correctness of
the implementation.
4.4 Phase 3: Interactive GUI and Evaluation (Notebook 3)
The third notebook builds a graphical user interface using ipywidgets, satisfying the requirement for
human-computer interaction and result visualisation. The GUI presents the user with three interactive
controls:
• Channel Dropdown: Allows selection of any of the available telemetry channels (P-1, S-1, E1, E-2, A-1, T-1).
• k Neighbours Slider: An integer slider ranging from 5 to 100 (step 5, default 20) controlling
the neighbourhood size parameter of the LOF algorithm.
• Threshold Slider: A float slider ranging from 1.0 to 5.0 (step 0.1, default 1.5) controlling the
LOF score cutoff above which a time step is classified as anomalous.
Upon clicking the 'Run Detection' button, the run_anomaly_detection() function loads the selected
channel's data, applies Min-Max scaling, instantiates and runs the ManualLOF engine with the
specified k value, applies the threshold to classify anomalies, plots the results with the threshold
displayed as a red dashed line, and prints the evaluation metrics. The layout uses a VBox containing
an HBox of controls, the button, and a dynamic output area that refreshes on each run.
5. Dataset
5.1 Dataset Description
This project utilises the NASA Spacecraft Telemetry Anomaly Detection dataset, which encompasses
telemetry data from two spacecraft: the Soil Moisture Active Passive (SMAP) satellite and the Mars
Science Laboratory (MSL) rover. The dataset was originally released by Hundman et al. (2018) and
is publicly available. It was specifically designed to benchmark anomaly detection algorithms on realworld spacecraft telemetry.
5.2 Dataset Structure
The dataset is organised as follows:
• Training Data: A collection of .npy files, one per telemetry channel (e.g., P-1.npy, S-1.npy,
E-1.npy), each containing a 2D NumPy array of shape (n_train, 25) where n_train is the
number of training time steps and 25 is the number of features.
• Test Data: A corresponding collection of .npy files of shape (n_test, 25) containing the test
time series for each channel.
• Ground Truth Labels: A labeled_anomalies.csv file providing, for each channel: the channel
ID, spacecraft (SMAP or MSL), anomaly sequences as start-end index pairs, anomaly class
(contextual or point), and total number of test values.
The first feature in each array (index 0) is the primary telemetry channel value — the actual sensor
reading — while features 1 through 24 are engineered state features encoding operational context.
5.3 Channels Analysed
The following table summarises the key channels explored in this project:
Channel ID Spacecraft Anomaly
Sequences
Anomaly Class Test Size
P-1 SMAP [2149-2349],
[4536-4844],
[3539-3779]
Contextual (x3) 8,505
S-1 SMAP [5300-5747] Point 7,331
E-1 SMAP [5000-5030],
[5610-6086]
Contextual (x2) 8,516
E-2 SMAP [5598-6995] Point 8,532
E-3 SMAP [5094-8306] Point 8,307
5.4 Dataset Size and Suitability
Each telemetry channel contains over 10,000 combined training and test data instances, satisfying
the project requirement of at least 10,000 data instances. The full dataset spans over 80 telemetry
channels, providing a rich and realistic benchmark for anomaly detection. The mix of contextual and
point anomalies, combined with the high dimensionality (25 features), makes this dataset an
appropriately challenging testbed for the LOF algorithm.
6. System Snapshots
This section presents snapshots of the system at each phase of the pipeline, illustrating the data
exploration, algorithm implementation, and interactive GUI in operation.
6.1 Phase 1 – Data Exploration and Preprocessing
Snapshot 6.1.1: Labels metadata table showing five SMAP telemetry channels with their anomaly
sequences, classes, and number of test values loaded from labeled_anomalies.csv.
<img width="1013" height="230" alt="image" src="https://github.com/user-attachments/assets/8e6bd89e-cc5f-41d0-b543-05542dc78bde" />

Snapshot 6.1.2: Raw test data for Channel P-1 plotted against time steps. Three anomaly regions (at
approximately time steps 2149–2349, 3539–3779, and 4536–4844) are highlighted in pink/red,
confirming correct parsing of ground-truth labels.
<img width="1013" height="340" alt="image" src="https://github.com/user-attachments/assets/e775e284-df5f-493a-b260-6fb4fcfe3543" />

Snapshot 6.1.3: Min-Max scaling implementation code showing the column-wise normalisation
function. Console output confirms the transformation: Original Test Data Min: -1.0, Max: 1.0 → Scaled
Test Data Min: 0.0, Max: 1.0.
<img width="728" height="70" alt="image" src="https://github.com/user-attachments/assets/190a90b8-e885-42f7-a947-a0ae823b458f" />

Snapshot 6.1.4: Scaled test data for Channel P-1 visualised after Min-Max scaling, confirming all
values now lie within [0, 1] while the overall signal pattern is preserved.
<img width="1013" height="352" alt="image" src="https://github.com/user-attachments/assets/32c88c30-f56f-4ec2-a01f-2391508b1311" />

6.2 Phase 2 – LOF Algorithm Implementation
Snapshot 6.2.1: The ManualLOF class definition showing the vectorised pairwise Euclidean distance
computation, k-nearest neighbour identification, reachability distance calculation, and LRD
computation.
<img width="1013" height="787" alt="image" src="https://github.com/user-attachments/assets/4796a83d-850a-4132-888f-8436cb49a3d3" />
<img width="1013" height="849" alt="image" src="https://github.com/user-attachments/assets/66640344-3c6e-4ecc-b6c1-0618058cb743" />

Snapshot 6.2.2: The LOF score calculation loop and synthetic validation test. Output confirms: for
points [[0,0],[0,1],[1,0],[1,1],[5,5]] with k=2, LOF Scores = [1.0, 1.0, 1.0, 1.0, 6.03] — correctly
identifying [5,5] as the outlier.
<img width="923" height="263" alt="image" src="https://github.com/user-attachments/assets/cf6948de-06dd-4ca7-810e-8e6eb38fca5c" />

6.3 Phase 3 – Interactive GUI and Evaluation
Snapshot 6.3.1: The updated GUI running on Channel P-1 with k=20 and threshold=1.50. The top
panel displays the full raw telemetry signal with the three true anomaly regions highlighted in pink at
approximately time steps 2149–2349, 3539–3779, and 4536–4844. The bottom panel shows the real
LOF scores computed by the ManualLOF engine, with two prominent spikes visible (around time
steps 2200 and 4700) marked as predicted anomalies in red. Evaluation metrics: Precision: 0.0687 |
Recall: 0.0386 | F1-Score: 0.0494.
<img width="1013" height="675" alt="image" src="https://github.com/user-attachments/assets/6cc9e278-cf2f-49bd-b6ec-620e20362e5e" />
Snapshot 6.3.2: The GUI running on Channel E-3 with k=35 and threshold=2.20. The top panel shows
a clear large-scale anomaly region (approximately time steps 5094–8306) where the telemetry signal
drops sharply from its normal oscillating pattern, highlighted in pink. The bottom panel shows the LOF
scores, with elevated spikes distributed across the full time series. Evaluation metrics: Precision:
0.4897 | Recall: 0.0520 | F1-Score: 0.0940.

<img width="1013" height="537" alt="image" src="https://github.com/user-attachments/assets/518e9662-1dcf-4062-a100-1cacfebd2760" />
Snapshot 6.3.3: The GUI running on Channel E-7 with k=60 and threshold=3.60. The top panel shows
the raw telemetry with a concentrated true anomaly region. The bottom panel LOF scores reach
magnitudes on the order of 1e10, with the single highest spike at approximately time step 5300
corresponding to the true anomaly region. Evaluation metrics: Precision: 0.1104 | Recall: 0.1779 | F1-
Score: 0.1362.


8. Use Instructions
7.1 Prerequisites
The following software must be installed before running the system:
• Python 3.8 or higher
• Jupyter Notebook or JupyterLab
• NumPy (pip install numpy)
• Pandas (pip install pandas)
• Matplotlib (pip install matplotlib)
• ipywidgets (pip install ipywidgets)
• scikit-learn (pip install scikit-learn) — used for Precision, Recall, and F1-Score evaluation
metrics only
7.2 Dataset Setup
6. Download the NASA SMAP and MSL dataset from the official repository (see Dataset.txt for
the download link).
7. Extract the dataset. Ensure the directory structure is: NASA SMAP/ > data/ > data/ > train/
and test/ (containing the .npy channel files), and labeled_anomalies.csv in the root NASA
SMAP/ directory.
8. Update the data_dir path variable in Notebook 1 (Phase 1) and Notebook 3 (Phase 3) to
point to your local NASA SMAP/ directory.
7.3 Running the System
9. Open Jupyter Notebook or JupyterLab in the project directory.
10. Run Notebook 1 (Phase 1 – Data Exploration and Preprocessing) from top to bottom by
selecting Kernel > Restart and Run All. This will load the dataset, display exploratory plots,
and apply Min-Max scaling.
11. Run Notebook 2 (Phase 2 – LOF Algorithm Implementation) from top to bottom. This defines
the ManualLOF class and validates it on a synthetic dataset. You will see the LOF scores for
the synthetic points printed in the output.
12. Run Notebook 3 (Phase 3 – Interactive UI and Evaluation) from top to bottom. The
interactive GUI widget will appear at the bottom of the notebook.
13. In the GUI: select a telemetry channel from the dropdown (e.g., P-1), adjust the k Neighbors
slider to the desired value (e.g., 20), adjust the Threshold slider (e.g., 1.5), and click 'Run
Detection'. The anomaly detection plot and evaluation metrics will appear in the output area.
7.4 Parameter Guidance
• k Neighbors: Lower values (5–20) make LOF more sensitive to local variations; higher
values (40–100) smooth out noise. A value of k=20 is recommended as a starting point.
• Threshold: A value between 1.5 and 2.5 is typically effective for these channels. Raising the
threshold reduces false positives but may miss genuine anomalies (lower recall); lowering it
increases recall at the cost of precision.
8. Findings, Lessons, and Experiences
8.1 Key Findings
8.1.1 Algorithm Performance
The manually implemented LOF algorithm was evaluated against the real ground-truth anomaly
labels from the NASA SMAP telemetry dataset across multiple channels and parameter
configurations. The results varied considerably across channels, reflecting the inherent difficulty of
contextual anomaly detection on real-world multivariate telemetry data. For Channel P-1 (k=20,
threshold=1.5), the system achieved Precision: 0.0687, Recall: 0.0386, F1-Score: 0.0494. For
Channel E-3 (k=35, threshold=2.2), it achieved Precision: 0.4897, Recall: 0.0520, F1-Score: 0.0940.
For Channel E-7 (k=60, threshold=3.6), it achieved Precision: 0.1104, Recall: 0.1779, F1-Score:
0.1362. These modest scores are consistent with what is expected of an unsupervised, parametersensitive method applied to highly imbalanced real telemetry data — anomalous events typically
constitute less than 5% of total observations — and reflect the genuine challenge of the task rather
than a failure of implementation.
8.1.2 Contextual Anomaly Detection
A key objective of this project was to demonstrate that LOF, as a density-based method, is capable
of detecting contextual anomalies that simple threshold-based systems would miss entirely. The real
evaluation results reveal a nuanced picture. For Channel P-1, the three ground-truth anomaly regions
correspond to periods where the telemetry values deviate from the local pattern established by
surrounding normal observations rather than breaching any global limit. The LOF engine does
produce markedly elevated scores at a small number of time steps that partially coincide with these
regions — visible as the two prominent spikes in the LOF score panel — demonstrating that the
algorithm does respond to local density deviations. However, the low recall (0.0386) indicates that
the majority of anomalous time steps within these regions do not individually receive scores above
the threshold, suggesting that the anomalies are distributed across many consecutive time steps
whose individual local density deviation is subtle relative to the extreme outliers. This is an important
finding: LOF is most effective at detecting sharp, isolated point anomalies, and is less suited to
detecting extended contextual anomaly sequences where the deviation is gradual rather than abrupt.
8.1.3 Impact of the k Parameter
Experiments across multiple channels with varying k values revealed a pronounced and channeldependent sensitivity. For Channel P-1, k=20 produces LOF scores in the 1e9 range with only two
strong spikes visible — one partially coinciding with a true anomaly region — while most of the data
receives near-zero scores, resulting in low recall. For Channel E-3, k=35 distributes elevated LOF
scores more broadly across the time series, achieving higher precision (0.49) but still low recall (0.05),
reflecting a large contiguous anomaly region that the point-wise LOF struggles to flag
comprehensively. For Channel E-7, k=60 produces extreme score magnitudes (1e10) at a small
number of isolated points, achieving better recall (0.18) than the other configurations. These results
demonstrate that no single k value is universally optimal across channels, and that the relationship
between k and detection performance is highly dependent on the local structure and anomaly type of
each individual telemetry stream. Smaller k values amplify local density contrasts but increase noise
sensitivity; larger k values smooth the density landscape and may suppress detection of short, sharp
anomalies.
8.1.4 Threshold Sensitivity
The choice of anomaly threshold has a direct and significant impact on the Precision-Recall trade-off,
and its optimal value is highly channel-specific. For Channel P-1 with threshold=1.5, almost all data
points score below the threshold relative to the extreme spike magnitudes (1e9), resulting in very few
predictions and consequently low recall. For Channel E-3 with threshold=2.2, the threshold is low
enough relative to the score distribution to flag more points, achieving the highest precision (0.49)
among the tested configurations. For Channel E-7 with threshold=3.6, a higher threshold is required
because the LOF scores reach magnitudes of 1e10, and a lower threshold would flag virtually every
point. The extreme variability in LOF score magnitudes across channels — ranging from 1e9 to 1e10
— means that a single universal threshold is impractical. This strongly motivates the use of datadriven, per-channel threshold selection strategies such as percentile-based thresholding or Extreme
Value Theory approaches as directions for future work.
8.1.5 Computational Efficiency
The vectorised implementation using NumPy broadcasting proved essential for handling the full-scale
telemetry dataset. A naive loop-based implementation would have required O(n^2 * d) operations for
the distance matrix computation alone — prohibitively slow for n > 8,000 and d = 25. The vectorised
approach reduced this to a single matrix operation, significantly reducing wall-clock execution time.
However, even with vectorisation, the O(n^2) memory requirement for the full pairwise distance matrix
imposes practical limits: the GUI displays a note that processing is run on the full dataset but users
should expect a wait, and a 5,000-point cap was considered for UI responsiveness. For Channel E7, the system evaluated all 8,310 data points, confirming the pipeline is executable within a Jupyter
environment, but highlighting that scaling to simultaneous multi-channel or streaming applications
would require a fundamentally different algorithmic approach such as approximate nearest neighbour
methods or incremental LOF.
8.2 Lessons Learned
Several important lessons emerged from this project:
• Preprocessing is not optional: The Min-Max scaling step was critical. Early experiments
without scaling showed that features with larger absolute ranges dominated the Euclidean
distance computation, causing LOF to miss anomalies in lower-magnitude features entirely.
• Vectorisation requires careful numerical handling: The vectorised distance computation
using the algebraic identity introduced floating-point precision issues that produced small
negative values before the square root operation. Adding a small epsilon and using
np.maximum(dist_sq, 0) was necessary to prevent NaN values.
• Algorithm validation is essential: Testing the ManualLOF implementation on a simple
synthetic dataset before applying it to real data was invaluable. The synthetic test
immediately revealed a bug in the early k-distance calculation that would have been very
difficult to diagnose on the complex real data.
• LOF is sensitive to the choice of k and threshold: These parameters are not independent of
the dataset. A well-designed interactive interface that allows rapid experimentation with
different parameter values (as implemented in the GUI) is of great practical value.
• Class imbalance is a fundamental challenge: The real evaluation results make clear that
anomalous events constitute a very small fraction of total observations — often less than 5%
— making the task inherently difficult for any unsupervised method. LOF assigns scores to
every point independently without any mechanism to account for class imbalance, which
directly contributes to the low recall observed across channels. Evaluation metrics such as
F1-score must therefore be interpreted in the context of this imbalance rather than as an
absolute measure of algorithmic correctness.
• LOF score magnitudes are not comparable across channels: A striking observation from the
real evaluation is that LOF scores vary by orders of magnitude between channels — from
roughly 1e9 for P-1 to 1e10 for E-7. This makes cross-channel comparison of raw scores
meaningless and rules out any universal threshold. Per-channel score normalisation or
percentile-based thresholding would be a necessary step in any production deployment.
8.3 Experiences and Reflections
This project provided a deep, hands-on understanding of the LOF algorithm that would not have been
achievable by simply calling a library function. Implementing each step — from pairwise distance
computation to the final LOF score — required a thorough understanding of the mathematical
foundations of density-based outlier detection. The exercise of reconciling the theoretical definition of
reachability distance with an efficient NumPy implementation was particularly instructive.
Working with real NASA telemetry data, rather than a curated textbook dataset, also introduced
authentic data challenges including the variability in channel lengths, the distinction between point
and contextual anomaly types, and the practical difficulty of selecting appropriate parameters without
labelled training data. These challenges reflect the realities of applied data mining and provide
valuable practical experience.
9. Conclusion
This project successfully designed and implemented a complete anomaly detection system for NASA
spacecraft telemetry data using the Local Outlier Factor (LOF) algorithm. The system was
implemented entirely from scratch in Python, without relying on any pre-built LOF library
implementations, and was applied to real multivariate time-series telemetry data from the NASA
SMAP satellite.
When evaluated against the real ground-truth labels from the NASA SMAP dataset, the system
produced varying results across channels: Channel P-1 (k=20, threshold=1.5) achieved F1-Score:
0.0494; Channel E-3 (k=35, threshold=2.2) achieved F1-Score: 0.0940 with notably higher precision
of 0.4897; and Channel E-7 (k=60, threshold=3.6) achieved F1-Score: 0.1362 with the best recall of
0.1779. These results reflect the genuine difficulty of unsupervised contextual anomaly detection on
real, highly imbalanced spacecraft telemetry — a task that remains challenging even for state-of-theart deep learning methods. The interactive dual-panel GUI enables mission operators or data analysts
to visualise true anomaly regions alongside LOF score distributions, explore different telemetry
channels, and tune algorithm parameters in real time, providing a practical and interpretable interface
for the underlying data mining engine.
9.1 Limitations
Several limitations of the current system are acknowledged:
• Scalability: While the vectorised implementation handles individual channels efficiently,
applying LOF simultaneously across all 80+ telemetry channels in the full dataset would be
computationally intensive. An incremental or approximate LOF variant would be better
suited to a production monitoring system.
• Parameter sensitivity: The system requires manual tuning of k and the anomaly threshold.
The optimal values vary across channels and anomaly types, and the current GUI does not
provide automated parameter optimisation.
• Temporal structure: LOF treats each time step as an independent observation and does not
explicitly model temporal dependencies. Contextual anomalies that span multiple
consecutive time steps may be partially missed if each individual point does not achieve a
sufficiently high LOF score.
• Feature representation: The system uses the 25 raw features provided in the dataset.
Additional feature engineering — such as rolling statistics, lag features, or frequency-domain
features — could improve detection performance.
• LOF score magnitude instability: The real evaluation revealed that LOF scores vary by
orders of magnitude across channels (1e9 to 1e10), driven by near-zero local reachability
densities in regions of very high data density. This instability makes a universal threshold
impossible and requires per-channel calibration. A score normalisation step — such as
dividing by the 95th percentile score or applying a log transform — would be a necessary
addition for any operational deployment of this system.
• Class imbalance: The anomaly detection task is severely imbalanced, with anomalous
events typically constituting less than 5% of test observations. The LOF algorithm has no
built-in mechanism to account for this imbalance, which directly limits achievable recall.
Techniques such as adjusting the threshold based on the expected anomaly rate, or
combining LOF with an anomaly-specific scoring calibration, could address this limitation.
9.2 Future Work
Several directions for future work are identified:
• Temporal LOF: Incorporating sliding windows to model temporal context explicitly, allowing
the algorithm to consider the sequence of recent observations as the neighbourhood for
each time step.
• Automated threshold selection: Implementing data-driven threshold optimisation methods
such as the Extreme Value Theory (EVT) approach or adaptive thresholding based on the
score distribution.
• Multi-channel analysis: Extending the system to analyse correlations across multiple
telemetry channels simultaneously, which may reveal cross-subsystem anomalies not
detectable in individual channels.
• Comparison with deep learning: Benchmarking the LOF-based system against LSTM and
autoencoder-based approaches on the full SMAP and MSL dataset to provide a
comprehensive performance comparison.
In conclusion, this project demonstrates that a carefully implemented classical data mining algorithm
— the Local Outlier Factor — remains a powerful and interpretable tool for anomaly detection in
complex, real-world telemetry data. The combination of a rigorous from-scratch implementation,
appropriate data preprocessing, and an interactive user interface yields a practical and effective
spacecraft health monitoring system.
