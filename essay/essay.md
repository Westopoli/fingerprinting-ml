<!-- Editing copy of the essay (version 2, after the audit fixes, 2026-12-01).
     Edit the words here; main.tex is the version that gets submitted, and your edits will be
     copied back into it. Leave numbers, tables and citations as they are unless one is wrong. -->

# Do the Public Walkie-Talkie Files Implement the Defense as Described? A Small Reproduction with k-Nearest Neighbors

Westley Yarlott · University of South Florida · (email)

## Abstract

Website fingerprinting lets an eavesdropper guess which website a Tor user is visiting from the pattern of encrypted traffic alone. Walkie-Talkie is a defense that pads a visit so that it looks like a visit to a second, decoy website. I reproduce its evaluation using the authors' public dataset, a hand-written k-nearest-neighbors (kNN) attacker, and a logistic regression baseline, and I check whether the public defended files follow the padding rule the paper describes. They do not fully: 29% of them are not the same recording as the undefended file they are named after; in the rest, no fake bursts are ever added; and in a sample, most identified decoys were padded one-way only. On these files my kNN attacker reaches 40.4% accuracy, down from 77.1% on undefended traffic. When I apply the rule as the paper states it (two-way padding with fake bursts), accuracy falls further, to 25.1% with random decoys, but the bandwidth cost rises from 30% to 76%. Pairing websites of similar size is cheaper yet leaves the attacker at 49.2%. How decoys are chosen matters more than the padding rule, and all results are for simulated padding.

# Introduction

Tor hides what a user sends and who they are talking to, but it does not hide *how much* is sent or *in which direction*. An eavesdropper on the user’s own network, such as an internet provider, can record that pattern and compare it against patterns collected in advance from known websites. This is a website fingerprinting attack, and with machine learning it can identify the website in a large majority of visits (Wang et al. 2014).

Walkie-Talkie (Wang and Goldberg 2017) is a defense designed to stop this cheaply. It makes a visit to one page look the same as a visit to a second, decoy page by adding fake traffic to both until they match. If two pages look identical, the paper argues, no attacker can pick the right one more than half the time. The paper reports that the kNN attack of Wang et al. (2014) falls from 95% to 28% accuracy at a bandwidth cost of about 31%, and the authors published the traffic they used.

This project started as a replication of that before-and-after comparison with models from an introductory machine learning course. While checking the data, I found that the public defended files do not match the paper’s description in three ways, and the project became a question: *does the public dataset deliver the defense the paper describes, and what happens when the described rule is applied exactly?*

My contributions are:

- **An audit of the public defended dataset.** Of 10,000 file pairs, 2,858 (29%) are not the same recording before and after. In the 7,142 that are, the defense never adds a fake burst, and of 177 decoys I could identify in a sample, 131 were padded one-way only (Section 4.4).

- **A reproduction with simple models.** A hand-written kNN attacker reaches 77.1% on undefended traffic and 40.4% on the public defended files when it trains on defended traffic. Training only on undefended traffic gives 33.6%, which would understate the risk (Section 4.3).

- **A controlled comparison of the padding rule and of decoy choice.** With my own implementation and identical decoys, two-way padding with fake bursts lowers kNN accuracy compared with one-way padding under both ways of choosing decoys that I tried, at 12 to 18 points more bandwidth. The choice of decoys changes accuracy by far more than the padding rule does (Section 4.5).

None of this is a new attack or a new defense, and I do not claim the paper’s results are wrong: its own table reports accuracies of 41% and 44% for two other attacks on defended traffic, the same range as mine. The finding is narrower. The public files are not a faithful implementation of the rule in the paper, and anyone reproducing the paper from them should know that.

# Related Work

#### Attacks.

Wang et al. (2014) introduced the kNN attack this project is modeled on. It describes each visit with a few thousand hand-designed features, such as total size, the order of sent and received packets, and burst lengths, and learns a weight for each feature. Hayes and Danezis (2016) showed with k-fingerprinting that a much smaller set of summary statistics carries most of the signal, and ranked features by importance; I use their ranking to choose which summaries to keep. Later attacks replaced hand-designed features with deep learning. Deep Fingerprinting (Sirinam et al. 2018) feeds the raw sequence of directions to a convolutional network and reports over 98% accuracy on undefended Tor traffic. Tik-Tok (Rahman et al. 2020) adds packet timing to that input.

#### Defenses.

Early defenses such as Tamaraw (Cai et al. 2014) send traffic at a constant rate, which is effective but can double the bandwidth and delay. WTF-PAD (Juarez et al. 2016) lowers the cost by adding padding only in the gaps between bursts. Walkie-Talkie (Wang and Goldberg 2017) takes a different route: the browser talks in strict turns (half-duplex), which turns a visit into a clean list of burst sizes, and those bursts are then padded to match a decoy page. FRONT (Gong and Wang 2020) later showed that random padding concentrated at the start of a visit can protect without any added delay.

#### Critiques of Walkie-Talkie.

Follow-up work has questioned how well Walkie-Talkie holds up outside its original evaluation. Sirinam et al. (2018) report that their attack reaches 49.7% against it, close to the 50% ceiling, and that accuracy is far higher when decoys are not paired symmetrically. Rahman et al. (2020) show that timing, which burst padding does not hide, is enough to identify most visits in simulated Walkie-Talkie traffic (about 73–81% from timing alone, and 97% when timing is combined with direction), and point out that the timestamps of simulated fake packets are essentially arbitrary. Gong et al. (2021) implemented Random-WT, a variant that uses no decoys and instead pads real bursts and adds fake bursts at random, on the live Tor network; Deep Fingerprinting still reached 91% against it. Mathews et al. (2023) argue more broadly that low-cost defenses tend to look better in their original evaluations than under independent testing.

#### Where this project fits.

These studies generate their own Walkie-Talkie traffic. I could not find a published examination of the original authors’ public defended files, which are the natural starting point for anyone reproducing the paper. This project examines those files directly, using models simple enough to implement by hand.

# System Design

All figures and tables in Section 4 are produced by two scripts, `run.py` and `run_defense.py`. The models, preprocessing, and defense are written from scratch in numpy. scikit-learn is used only for two helper functions that split the data.

## Data

I use two public files from the Walkie-Talkie authors (Wang, n.d.): undefended visits recorded with a half-duplex browser, and the same visits “after fake cells have been added.” Each visit is one text file. Each line is one Tor cell, a fixed 512-byte unit, with two values: the time in seconds since the visit began, and the direction ($`+1`$ sent by the browser, $`-1`$ sent by the website). A visit is therefore a table of shape (number of cells) $`\times`$ 2. Because every cell is the same size, the files carry no size column; the amount of data is simply the number of lines.

The undefended file holds 108 websites with 100 to 112 visits each; the defended file holds 100 websites with exactly 100 visits each. I keep the 10,000 visits that appear in both, so every website has exactly 100 visits and the classes are balanced.

## Features

kNN and logistic regression need every example to be a list of numbers of the same length, but visits range from 51 to about 49,000 cells. I summarize each visit as 38 numbers in five groups:

- **General (5):** total cells, cells sent, cells received, fraction sent, total time.

- **Ordering (4):** mean and standard deviation of the positions of sent cells in the visit, and the same for received cells.

- **Concentration (4):** the number of sent cells in each block of 30 cells, summarized by mean, standard deviation, median, and maximum.

- **Bursts (5):** a burst is a run of cells in the same direction. I record the number of sent bursts and the mean and maximum size of sent and of received bursts.

- **Opening (20):** the direction of each of the first 20 cells.

The groups follow Wang et al. (2014), with the long per-packet lists replaced by the summary statistics that Hayes and Danezis (2016) found most useful. I leave out their packet-size features, which carry no information when all cells are the same size. The burst definition is the one Walkie-Talkie pads.

## Split and preprocessing

I hold out 20 visits per website (2,000 in total) as a test set and never use it for any decision. The other 8,000 visits are the training set, which gives tables of shape $`8{,}000\times38`$ and $`2{,}000\times38`$ before outlier removal. Model settings are chosen by 10-fold cross-validation inside the training set: it is cut into ten equal parts with the same number of visits per website, and each part takes one turn as the validation set while the other nine are used for training.

Two preprocessing steps are fitted on training data only and then applied unchanged to validation and test data:

- **Outlier removal.** Within each website, a training visit is dropped if its total cell count falls outside $`[Q_1 - 1.5\,\mathrm{IQR},\; Q_3 + 1.5\,\mathrm{IQR}]`$. This removes about 9% of training visits: unusually short ones, which are likely failed page loads, and unusually long ones. Test visits are never removed, so the test score is not flattered.

- **Scaling.** Each feature is z-scored, $`(x-\mu)/\sigma`$, so that features measured in thousands of cells do not swamp features measured in single digits when distances are computed.

I also measured the Pearson correlation between every pair of features and tested whether dropping near-duplicates helps; the result is in Section 4.2.

## Models

#### k-nearest neighbors (main model).

To classify a visit, the model finds the $`k`$ training visits with the smallest Minkowski distance, $`D(x,y) = \left(\sum_i |x_i-y_i|^p\right)^{1/p}`$, and predicts the most common website among them. Ties go to the closest neighbor. The settings to choose are $`k`$ and $`p`$ ($`p=1`$ is city-block distance and $`p=2`$ is straight-line distance). kNN has no penalty term; $`k`$ plays that role, since a larger $`k`$ gives a smoother, simpler decision rule.

#### Logistic regression (baseline).

The baseline is logistic regression with an L2 penalty, trained by gradient descent. Because there are 100 websites, I train one yes-or-no model per website and predict the website whose model is most confident (one-vs-all). The setting to choose is the penalty strength $`\lambda`$. I use a learning rate of 1.0 on z-scored features and 10,000 gradient steps, a limit set by running time.

## The defense

Walkie-Talkie turns a visit into its list of burst sizes. To hide page $`A`$ behind decoy $`B`$, each burst is padded with fake cells up to the larger of the two: $`\hat b_i = \max(b^{A}_i, b^{B}_i)`$. I implement two versions of this rule.

- **Two-way padding (the paper’s rule).** Both $`A`$ and $`B`$ are padded to the same list. If one has fewer bursts, it receives fake bursts until the lengths match. For example, $`[5,2]`$ and $`[3,8,4]`$ both become $`[5,8,4]`$.

- **One-way padding (the rule most public files appear to follow).** Only $`A`$ is padded, the decoy is cut off at $`A`$’s burst count, and no fake bursts are added. $`[5,2]`$ with decoy $`[3,8,4]`$ becomes $`[5,8]`$, while the decoy is left as it was.

Decoys are chosen in two ways. *Random pairing* gives every visit one partner visit from a different website, so one website’s visits are spread over many partner websites. *Similar-size pairing* ranks the 100 websites by their median cell count and pairs neighbors in that ranking, so each website has one fixed partner of similar size and visit $`n`$ of one is paired with visit $`n`$ of the other. This is my simplified stand-in for the paper’s method, which pairs each page with the decoy that needs the least padding.

Together with the public files this gives four kinds of dataset, summarized in Table 1. The comparison that isolates the padding rule is M1 against M2 under the same pairing: they use the same recordings and the same decoys and differ only in the rule.

| **Name** | **What it is**                            |
|:---------|:------------------------------------------|
| N        | Undefended visits (public)                |
| P        | Public defended files                     |
| M1       | N with my one-way padding                 |
| M2       | N with my two-way padding and fake bursts |

The four datasets. M1 and M2 share the same decoy pairs. {#tab:datasets}

# Evaluation

## Setup

All experiments ran on an Apple M1 Pro laptop with 16 GB of memory, using Python 3.13 and numpy 2.5. The two scripts take about an hour in total, most of it logistic regression training.

Because every website has the same number of visits, I report plain accuracy; random guessing scores 1%. For the defense I also report *bandwidth overhead*, the number of fake cells divided by the number of real cells. I do not report time overhead, for a reason given in Section 4.6.

The attacker is evaluated in two ways. An *unaware* attacker trains on undefended visits and is tested on defended ones. An *aware* attacker trains and tests on defended visits. The defense is public, so anyone can collect defended examples, and the aware attacker is the realistic one. The original paper runs cross-validation on its defended dataset, so it most likely evaluates an aware attacker as well. I use the aware attacker as the main number and report the unaware one to show how much it differs.

## Choosing the settings

<figure id="fig:knn" data-latex-placement="t">
<img src="../results/knn_grid.png" />
<figcaption>kNN training and validation accuracy from 10-fold cross-validation on undefended visits, for each <span class="math inline"><em>k</em></span> and both distance types.</figcaption>
</figure>

#### kNN.

I tried every combination of $`k \in \{1,3,\dots,15\}`$ and $`p \in \{1,2\}`$ (Figure 1). City-block distance beat straight-line distance at every $`k`$, and validation accuracy fell steadily as $`k`$ grew, from 78.1% at $`k=1`$ to 70.6% at $`k=15`$. The best setting on undefended data is $`k=1`$, $`p=1`$. Training accuracy at $`k=1`$ is 100% by construction, since every training visit is its own nearest neighbor, so I judge only by validation accuracy. A likely reason $`k=1`$ wins is that repeated loads of the same page give very similar feature values, so the single closest visit is usually the right website.

On the public defended data the same search chooses $`k=9`$ (39.1% validation, against 30.4% at $`k=1`$), the expected pattern for noisier data. I therefore tune $`k`$ and $`p`$ separately for each dataset.

#### Preprocessing checks.

With $`k=1`$, $`p=1`$, I re-ran cross-validation with one step changed at a time (Table 2). No change improved accuracy. Outlier removal and scaling each make a difference of under one point, which is too small to call a real gain; I keep them because they are standard practice and do no harm. Dropping highly correlated features lowered accuracy, so all 38 are kept.

| **Variant**                       | **Validation** |
|:----------------------------------|---------------:|
| All steps on, 38 features         |       **78.1** |
| Without outlier removal           |           77.9 |
| Without z-score scaling           |           77.3 |
| Drop 5 features with $`|r|>0.95`$ |           77.5 |
| Drop 7 features with $`|r|>0.90`$ |           75.7 |

Preprocessing checks: kNN validation accuracy (%), 10-fold cross-validation. {#tab:pipeline}

#### Logistic regression.

I searched $`\lambda \in \{0, 0.01, 0.1, 1, 10\}`$ (Figure 2). Validation accuracy was highest with no penalty (71.2%) and fell to 63.0% at $`\lambda=10`$. Training accuracy fell alongside it, from 81.8% to 72.4%. If the penalty were curing overfitting, it would lower training accuracy while raising validation accuracy; that never happens here. A ten-point gap between training and validation remains at every $`\lambda`$, so the model does not generalize perfectly, but the penalty does not close that gap.

The number of gradient steps mattered more than $`\lambda`$. With 1,000 steps the model reached only 63.8% validation accuracy, so I raised the limit to 10,000. It is still not fully converged: on one fold, validation accuracy was 69.4%, 70.8% and 72.0% after 10,000, 20,000 and 30,000 steps. The baseline is therefore slightly understated.

<figure id="fig:lambda" data-latex-placement="t">
<img src="../results/logreg_lambda.png" />
<figcaption>Logistic regression training and validation accuracy for each penalty strength <span class="math inline"><em>λ</em></span>.</figcaption>
</figure>

## Attacker results on the public files

| **Train $`\rightarrow`$ test**                |  **kNN** | **LogReg** |
|:----------------------------------------------|---------:|-----------:|
| Undefended $`\rightarrow`$ undefended         |     77.1 |       70.9 |
| Defended $`\rightarrow`$ defended (aware)     | **40.4** |       39.2 |
| Undefended $`\rightarrow`$ defended (unaware) |     33.6 |       32.6 |
| Aware, same-recording pairs only              |     49.8 |       47.3 |

Test accuracy (%) on the 2,000 held-out visits. kNN uses $`k=1`$ when trained on undefended visits and $`k=9`$ when trained on defended visits, both with $`p=1`$. The last row uses the 1,431 test visits whose defended file is the same recording as the undefended one. {#tab:attacker}

Table 3 gives the final test results.

#### Main model against baseline.

kNN beats logistic regression on undefended traffic by six points (77.1% against 70.9%). My kNN is well below the 95% of the original attack, which uses thousands of features with learned weights; I use 38 features with equal weights.

#### The defense on the public files.

The aware kNN attacker is right 40.4% of the time on the public defended files, about half its undefended accuracy. The paper reports 28% for its kNN attack and 41% and 44% for two other attacks on defended traffic, so my number is within the range the paper itself reports, although above its figure for kNN. The unaware attacker scores 33.6%, seven points lower: an evaluation that trains only on undefended traffic would understate the risk.

#### The two models converge.

On defended traffic the models are nearly tied (40.4% and 39.2%). The advantage kNN has on clean data largely disappears once the data is padded.

## Auditing the public defended files

#### Not every pair is the same recording.

If a defended file is an undefended recording with fake cells inserted, every timestamp of the original must still appear in it. I tested this for all 10,000 pairs by looking up each undefended timestamp, as written in the file, in the defended file. The pairs split cleanly: in 7,142 every timestamp is found; in 2,829 fewer than 10% are found (usually only the shared starting value of zero); only 29 fall in between, and none between 90% and 100%. A matching rule that did not work would give a spread of partial matches, not two separate groups. In the 2,858 mismatched pairs the “defended” file is a different load of the same website.

This matters for the accuracy numbers, in a direction I did not expect. The aware kNN attacker scores 49.8% on test visits from same-recording pairs but only about 17% (95 of 569) on test visits from mismatched pairs. The mismatched files make the public dataset look *better* defended than its same-recording part is. I do not know why they are harder to classify.

#### No fake bursts in the same-recording pairs.

In all 7,142 same-recording pairs, the defended file has exactly as many bursts as the undefended one, and every burst is the same size or larger. About 43% of bursts receive padding. The paper’s rule adds fake bursts whenever the decoy has more bursts than the page. I could not check the mismatched pairs this way, because their before and after are different visits.

#### One-way padding in most identified cases.

For a sample of 300 same-recording pairs, I searched the undefended visits for a decoy that reproduces the defended burst list exactly under the one-way rule. Five visits had no padding. A decoy was found for 177 (for 22 of them more than one candidate fit, and I took the first); for the remaining 118 no decoy was found among the 10,000 visits I searched. Of the 177 identified decoys, 175 belonged to a different website, and 46 (26%) had a defended file with the same burst list as their partner. In the other 131, page and decoy remain different after the defense. For those visits the argument behind the 50% ceiling does not apply.

## Applying the padding rule as written

|          |              |           |         |          |             |
|:---------|:-------------|----------:|--------:|---------:|------------:|
|          |              | **Over-** |         | **Log-** |    **kNN,** |
| **Data** | **Decoys**   |  **head** | **kNN** |  **Reg** | **no time** |
| N        | –            |         0 |    77.1 |     70.9 |        75.1 |
| P        | unknown      |      30.3 |    40.4 |     39.2 |        36.9 |
| M1       | random       |      57.2 |    32.3 |     32.4 |        28.5 |
| M2       | random       |      75.5 |    25.1 |     28.0 |        19.8 |
| M1       | similar size |      50.3 |    63.9 |     61.9 |        55.9 |
| M2       | similar size |      62.8 |    49.2 |     51.5 |        16.4 |

Bandwidth overhead (%) and aware-attacker test accuracy (%) on each dataset. The last column is kNN without the total time feature. {#tab:defense}

Table 4 compares the datasets. In M2, I verified that all 10,000 visits have exactly the same burst list as their partner, under both pairings.

#### Two-way padding helps under both pairings.

With the decoys held fixed, changing one-way padding to two-way padding with fake bursts lowers kNN accuracy from 32.3% to 25.1% with random decoys, and from 63.9% to 49.2% with similar-size decoys. It costs 18 and 12 more points of bandwidth. With random decoys, the result (25.1% overall, 27.0% from burst features alone) is close to the paper’s reported 28% for kNN and 27% for burst features, while the public files give 40.4% and 42.4%. That is consistent with the paper’s evaluation having used the rule as written, but my decoys differ from the paper’s, so it is not proof.

#### Decoy choice matters more than the padding rule.

Similar-size pairing is cheaper than random pairing (63% against 76% overhead for two-way padding) but protects far less: 49.2% against 25.1%. The reason is what the attacker can learn. When each website has one fixed partner, two websites share one shape, and the attacker only has to choose between two. When every visit has a different random partner, a website no longer has a consistent shape at all. Random pairing is the stronger defense here, but a real browser could not use it, because it requires knowing the size of a visit before the page loads.

#### Neither pairing matches the public files.

The public files cost only 30.3% extra bandwidth; all four of my datasets cost 50% or more. This suggests the public decoys were chosen to keep padding small, as the paper describes, by a method better than my size ranking. My one-way dataset reproduces the public files’ padding rule but not their choice of decoys.

#### The 50% ceiling and the time feature.

With fixed website partners and two-way padding, the attacker should not beat 50%. kNN reaches 49.2%, and logistic regression 51.5%, slightly over. The cause is the total time feature: without it, kNN drops to 16.4%. Partners have identical burst lists, but each visit keeps the duration of its original recording, and that is enough to tell some partners apart. (The figure falls below 50% because each test visit has an exact copy, labeled as the partner website, in the training data.) On the other defended datasets the time feature adds three to five points.

#### Which features still leak.

Table 5 shows kNN accuracy using one feature group at a time. The burst group is the strongest on every dataset, and by itself scores slightly higher than all 38 features together, so the other groups add noise as well as signal for an unweighted kNN; choosing a subset of features is an obvious improvement I did not pursue. Burst *count* alone is weak (under 8% everywhere), so the unchanged burst count in the public files is not a strong fingerprint by itself.

| **Feature group** | **N** | **P** | **M1** | **M2** |
|:------------------|------:|------:|-------:|-------:|
| General (5)       |  57.0 |  25.9 |   22.1 |   18.9 |
| Ordering (4)      |  60.5 |  25.8 |   17.2 |   13.0 |
| Concentration (4) |  30.8 |  13.1 |   11.0 |    8.8 |
| Bursts (5)        |  78.8 |  42.4 |   36.8 |   27.0 |
| Opening (20)      |  10.6 |   5.9 |    3.9 |    3.0 |
| All 38            |  77.1 |  40.4 |   32.3 |   25.1 |

Aware kNN test accuracy (%) using one feature group at a time (random pairing for M1 and M2). Each column uses the $`k`$ and $`p`$ tuned for that dataset with all features. {#tab:groups}

## Limitations

#### The padding is simulated.

This is the most important limit. Neither the public defended files nor mine were recorded on a network running the defense. The paper states that burst molding was simulated after the data was collected, and the files show it: real cells keep their original timestamps, fake cells are inserted between them at evenly spaced times, and a defended visit ends at the same moment as the undefended one. In one example, a visit of 976 cells and its defended copy of 1,530 cells both end at 14.01 seconds. The paper assumes fake cells add no delay; whether that holds on a real network is not something this data can show. Timing in these files is therefore not trustworthy. I do not report time overhead, and the contribution of the total time feature, including the result above the 50% ceiling, should be read as a property of the simulation.

#### Timing is out of scope.

Rahman et al. (2020) showed that timing leaks a great deal about simulated Walkie-Talkie traffic. Two-way padding does nothing about that, and I do not claim it does.

#### A simple attacker.

My kNN reaches 77% on undefended traffic where published attacks exceed 95%. A stronger attacker would likely score higher on every dataset, so the comparisons between datasets are more meaningful than the absolute numbers.

#### Closed world, one split.

The attacker only has to choose among 100 known websites, and final numbers come from a single train/test split. Differences of a point or two should not be over-read.

#### Decoy pairing.

Neither of my pairings is the paper’s. Random pairing chooses a partner for each individual visit, which is not possible in practice. Similar-size pairing uses fixed website partners, as the paper does, but ranks by size instead of searching for the least padding.

#### The audit is partial.

The checks for fake bursts and one-way padding cover only same-recording pairs, and the decoy search found a decoy for 177 of 300 sampled visits. I cannot say how the other files were made.

# Conclusion

I set out to reproduce a before-and-after result for the Walkie-Talkie defense with models from an introductory course. On the authors’ public defended files, a hand-written kNN attacker falls from 77.1% to 40.4%, and a logistic regression baseline from 70.9% to 39.2%. The defense clearly works, and these numbers are within the range the paper reports across attacks.

The public files are not, however, a faithful implementation of the padding rule in the paper. In 29% of cases the defended file is a different recording; in the rest no fake bursts are added; and most decoys I could identify were padded one-way. Applying the rule as written lowers accuracy further under both ways of choosing decoys that I tried. The larger effect comes from the decoys themselves: random partners gave 25.1% at 76% overhead, fixed partners of similar size gave 49.2% at 63%, and the public files reach 30% overhead by a method I could not reproduce.

The lesson I take from this is to check that “before” and “after” data really are paired before comparing them; here it changed the measured accuracy by more than nine points. The natural next steps are to choose decoys by least padding as the paper does, to select features instead of using all 38, and to test on traffic recorded with the defense running, where timing can be measured honestly.

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-cai2014tamaraw" class="csl-entry">

Cai, Xiang, Rishab Nithyanand, Tao Wang, Rob Johnson, and Ian Goldberg. 2014. “A Systematic Approach to Developing and Evaluating Website Fingerprinting Defenses.” *ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 227–38.

</div>

<div id="ref-gong2020front" class="csl-entry">

Gong, Jiajun, and Tao Wang. 2020. “Zero-Delay Lightweight Defenses Against Website Fingerprinting.” *29th USENIX Security Symposium*, 717–34.

</div>

<div id="ref-gong2021wfdefproxy" class="csl-entry">

Gong, Jiajun, Wuqi Zhang, Charles Zhang, and Tao Wang. 2021. “WFDefProxy: Modularly Implementing and Empirically Evaluating Website Fingerprinting Defenses.” *arXiv Preprint arXiv:2111.12629*.

</div>

<div id="ref-hayes2016kfp" class="csl-entry">

Hayes, Jamie, and George Danezis. 2016. “<span class="nocase">k-fingerprinting</span>: A Robust Scalable Website Fingerprinting Technique.” *25th USENIX Security Symposium*, 1187–203.

</div>

<div id="ref-juarez2016wtfpad" class="csl-entry">

Juarez, Marc, Mohsen Imani, Mike Perry, Claudia Diaz, and Matthew Wright. 2016. “Toward an Efficient Website Fingerprinting Defense.” *European Symposium on Research in Computer Security (ESORICS)*, 27–46.

</div>

<div id="ref-mathews2023sok" class="csl-entry">

Mathews, Nate, James K. Holland, Se Eun Oh, Mohammad Saidur Rahman, Nicholas Hopper, and Matthew Wright. 2023. “SoK: A Critical Evaluation of Efficient Website Fingerprinting Defenses.” *IEEE Symposium on Security and Privacy (S&P)*, 969–86.

</div>

<div id="ref-rahman2020tiktok" class="csl-entry">

Rahman, Mohammad Saidur, Payap Sirinam, Nate Mathews, Kantha Girish Gangadhara, and Matthew Wright. 2020. “Tik-Tok: The Utility of Packet Timing in Website Fingerprinting Attacks.” *Proceedings on Privacy Enhancing Technologies* 2020 (3): 5–24.

</div>

<div id="ref-sirinam2018df" class="csl-entry">

Sirinam, Payap, Mohsen Imani, Marc Juarez, and Matthew Wright. 2018. “Deep Fingerprinting: Undermining Website Fingerprinting Defenses with Deep Learning.” *ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 1928–43.

</div>

<div id="ref-wangdata" class="csl-entry">

Wang, Tao. n.d. *Website Fingerprinting Data Sets*. <a href="https://www.cs.sfu.ca/~taowang/wf/data/" class="uri">Https://www.cs.sfu.ca/~taowang/wf/data/</a>.

</div>

<div id="ref-wang2014effective" class="csl-entry">

Wang, Tao, Xiang Cai, Rishab Nithyanand, Rob Johnson, and Ian Goldberg. 2014. “Effective Attacks and Provable Defenses for Website Fingerprinting.” *23rd USENIX Security Symposium*, 143–57.

</div>

<div id="ref-wang2017walkie" class="csl-entry">

Wang, Tao, and Ian Goldberg. 2017. “Walkie-Talkie: An Efficient Defense Against Passive Website Fingerprinting Attacks.” *26th USENIX Security Symposium*, 1375–90.

</div>

</div>
