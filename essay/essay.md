<!-- Editing copy of the essay (version 4: 20,000-step baseline, 2026-12-02).
     Edit the words here; main.tex is the version that gets submitted, and your edits will be
     copied back into it. Leave numbers, tables and citations as they are unless one is wrong. -->

# Do the Public Walkie-Talkie Files Implement the Defense as Described? A Small Reproduction with k-Nearest Neighbors

Westley Yarlott · University of South Florida · (email)

## Abstract

Website fingerprinting lets an eavesdropper guess which website a Tor user is visiting from the pattern of encrypted traffic alone. Walkie-Talkie is a defense that pads a visit so that it looks like a visit to a second, decoy website. I reproduce its evaluation using the authors' public dataset, a hand-written k-nearest-neighbors (kNN) attacker, and a logistic regression baseline, and I examine how the public defended files were built. Two things differ from the padding rule in the paper. No fake bursts are added in any file I could check, and each pair is merged by storing one padded recording under both websites' names: 2,858 of the 10,000 defended files are another website's padded visit. On these files the two attackers fall from 77.1% and 72.1% accuracy to 40.4% and 40.1%. With my own implementation, the paper's two-way rule with fake bursts lowers accuracy compared with one-way padding, but raises bandwidth cost from 57% to 76%, and how decoys are chosen changes accuracy far more than the padding rule does. All results are for simulated padding, and the copied files hide timing differences that a real deployment would not.

# Introduction

Tor hides what a user sends and who they are talking to, but it does not hide *how much* is sent or *in which direction*. An eavesdropper on the user’s own network, such as an internet provider, can record that pattern and compare it against patterns collected in advance from known websites. This is a website fingerprinting attack, and with machine learning it can identify the website in a large majority of visits (Wang et al. 2014).

Walkie-Talkie (Wang and Goldberg 2017) is a defense designed to stop this cheaply. It makes a visit to one page look the same as a visit to a second, decoy page by adding fake traffic to both until they match. If two pages look identical, the paper argues, no attacker can pick the right one more than half the time. The paper reports that the kNN attack of Wang et al. (2014) falls from 95% to 28% accuracy at a bandwidth cost of about 31%, and the authors published the traffic they used.

This project started as a replication of that before-and-after comparison with models from an introductory machine learning course. While checking the data, I found that the public defended files differ from the paper’s description in ways that affect how they can be used, and the project became a question: *does the public dataset deliver the defense the paper describes, and what happens when the described rule is applied exactly?*

My contributions are:

- **An audit of the public defended dataset.** In the 7,142 files that are a padded copy of their own undefended recording, no fake burst is ever added. The other 2,858 files hold a different website’s padded visit, and 2,350 of them are byte-for-byte identical to that other website’s defended file: a pair is merged by saving one padded recording under both names (Section 4.3).

- **A reproduction with simple models.** A hand-written kNN attacker reaches 77.1% on undefended traffic and 40.4% on the public defended files when it trains on defended traffic. Training only on undefended traffic gives 33.6% (Section 4.4).

- **A controlled comparison of the padding rule and of decoy choice.** With my own implementation and identical decoys, two-way padding with fake bursts lowers accuracy compared with one-way padding under both ways of choosing decoys that I tried, at 12 to 18 points more bandwidth. The choice of decoys changes accuracy by far more than the padding rule does (Section 4.5).

None of this is a new attack or a new defense, and I do not claim the paper’s results are wrong: its own table reports accuracies of 41% and 44% for two other attacks on defended traffic, the same range as mine. My point is about the dataset. Anyone reproducing the paper from the public files should know how those files were made, because it changes what the labels mean and what the timing can show.

# Related Work

#### Attacks.

Wang et al. (2014) introduced the kNN attack this project is modeled on. It describes each visit with a few thousand hand-designed features, such as total size, the order of sent and received packets, and burst lengths, and learns a weight for each feature. Hayes and Danezis (2016) showed with k-fingerprinting that a much smaller set of summary statistics carries most of the signal, and ranked features by importance; I use their ranking to choose which summaries to keep. Later attacks replaced hand-designed features with deep learning. Deep Fingerprinting (Sirinam et al. 2018) feeds the raw sequence of directions to a convolutional network and reports over 98% accuracy on undefended Tor traffic. Tik-Tok (Rahman et al. 2020) adds packet timing to that input.

#### Defenses.

Early defenses such as Tamaraw (Cai et al. 2014) send traffic at a constant rate, which is effective but costly in both bandwidth and delay. WTF-PAD (Juarez et al. 2016) lowers the cost by adding padding only when there is an unusually long gap in the traffic. Walkie-Talkie (Wang and Goldberg 2017) takes a different route: the browser talks in strict turns (half-duplex), which turns a visit into a clean list of burst sizes, and those bursts are then padded to match a decoy page. FRONT (Gong and Wang 2020) later showed that random padding concentrated at the start of a visit can protect without any added delay.

#### Critiques of Walkie-Talkie.

Follow-up work has questioned how well Walkie-Talkie holds up outside its original evaluation. Sirinam et al. (2018) report that their attack reaches 49.7% against it, close to the 50% ceiling, and that accuracy is far higher when decoys are not paired symmetrically. Rahman et al. (2020) show that timing, which burst padding does not hide, identifies most visits in simulated Walkie-Talkie traffic: 73% with raw timing, 81% with their timing features, and 97% when timing is combined with direction. They also point out that the timestamps of simulated fake packets are essentially arbitrary. Gong et al. (2021) made the first full implementation of Random-WT, a variant from the original paper’s appendix that uses no decoys and instead pads real bursts and adds fake bursts at random; Deep Fingerprinting still reached 91% against it. Mathews et al. (2023) re-evaluate several low-cost defenses and find that most protect less than first reported.

#### Where this project fits.

These studies generate their own Walkie-Talkie traffic. I could not find a published examination of the original authors’ public defended files, which are the natural starting point for anyone reproducing the paper. This project examines those files directly, using models simple enough to implement by hand.

# System Design

All figures and tables in Section 4 are produced by two scripts, `run.py` and `run_defense.py`. The models, preprocessing, and defense are written from scratch in numpy. scikit-learn is used only for two helper functions that split the data.

## Data

I use two public files from the Walkie-Talkie authors (Wang, n.d.): undefended visits recorded with a half-duplex browser, and the same visits “after fake cells have been added to merge cell sequences.” Each visit is one text file. Each line is one Tor cell, a fixed 512-byte unit, with two values: the time in seconds since the visit began, and the direction ($`+1`$ sent by the browser, $`-1`$ sent by the website). A visit is therefore a table of shape (number of cells) $`\times`$ 2. Because every cell is the same size, the files carry no size column; the amount of data is simply the number of lines.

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

The baseline is logistic regression with an L2 penalty, trained by gradient descent. Because there are 100 websites, I train one yes-or-no model per website and predict the website whose model is most confident (one-vs-all). The setting to choose is the penalty strength $`\lambda`$. I use a learning rate of 1.0 on z-scored features and 20,000 gradient steps, a limit set by running time (Section 4.2).

## The defense

Walkie-Talkie turns a visit into its list of burst sizes. To hide page $`A`$ behind decoy $`B`$, each burst is padded with fake cells up to the larger of the two: $`\hat b_i = \max(b^{A}_i, b^{B}_i)`$. I implement two versions of this rule.

- **Two-way padding (the paper’s rule).** Both $`A`$ and $`B`$ are padded to the same list. If one has fewer bursts, it receives fake bursts until the lengths match. For example, $`[5,2]`$ and $`[3,8,4]`$ both become $`[5,8,4]`$.

- **One-way padding.** Only $`A`$ is padded, the decoy is cut off at $`A`$’s burst count, and no fake bursts are added. $`[5,2]`$ with decoy $`[3,8,4]`$ becomes $`[5,8]`$, while the decoy is left as it was. This is how the public files pad a visit (Section 4.3), although they then reuse the padded visit for the decoy as well, which my one-way version does not.

Decoys are chosen in two ways. *Random pairing* gives every visit one partner visit from a different website, so one website’s visits are spread over many partner websites. *Similar-size pairing* ranks the 100 websites by their median cell count and pairs neighbors in that ranking, so each website has one fixed partner of similar size and visit $`n`$ of one is paired with visit $`n`$ of the other. This is my simplified stand-in for the paper’s method, which pairs each sensitive page one-to-one with the non-sensitive decoy that needs the least padding.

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

All experiments ran on an Apple M1 Pro laptop with 16 GB of memory, using Python 3.13 and numpy 2.5. The two scripts take under two hours in total, most of it logistic regression training.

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

I searched $`\lambda \in \{0, 0.01, 0.1, 1, 10\}`$ (Figure 2). Validation accuracy was highest with no penalty (72.8%) and fell to 63.0% at $`\lambda=10`$. Training accuracy fell alongside it, from 83.7% to 72.4%. If the penalty were curing overfitting, it would lower training accuracy while raising validation accuracy; that never happens here. A gap of nine to eleven points between training and validation remains at every $`\lambda`$, so the model does not generalize perfectly, but the penalty does not close that gap.

The number of gradient steps mattered more than $`\lambda`$. With 1,000 steps the model reached only 63.8% validation accuracy. To see how far longer training goes, I trained on the same 10 folds for up to 160,000 steps with $`\lambda \in \{0, 0.1, 1\}`$. With no penalty, validation accuracy was 71.2%, 72.8%, 73.7%, 74.6% and 75.4% after 10,000, 20,000, 40,000, 80,000 and 160,000 steps: still rising, but by less than two points per doubling. With $`\lambda=1`$ it stops improving by 40,000 steps, at 70.2%, so no penalty is best at every length. I use 20,000 steps, a limit set by running time, so the baseline is understated by about three points of validation accuracy; kNN (78.1%) stays ahead even at 160,000 steps.

<figure id="fig:lambda" data-latex-placement="t">
<img src="../results/logreg_lambda.png" />
<figcaption>Logistic regression training and validation accuracy for each penalty strength <span class="math inline"><em>λ</em></span> (20,000 gradient steps).</figcaption>
</figure>

## Auditing the public defended files

#### Is each defended file its own recording, padded?

If a defended file is an undefended recording with fake cells inserted, every timestamp of the original must still appear in it. I tested this for all 10,000 pairs of files with the same name, comparing the timestamps exactly. The pairs split cleanly: in 7,142 every timestamp is found, and in the other 2,858 fewer than 2% are found. I call the first group *same-recording* files and the second *copied* files, for the following reason.

#### The copied files are another website’s padded visit.

For every one of the 2,858 copied files, I found an undefended visit to a *different* website whose timestamps all appear in it. In 2,350 cases the copied file is byte-for-byte identical to that other visit’s own defended file. So 4,700 of the 10,000 defended files form 2,350 identical pairs, each stored under two websites’ names. This matches the dataset page’s description, fake cells “added to merge cell sequences”: a pair is merged by padding one visit and saving the result under both names, and the decoy website’s own recording is not used at all. I could not explain the remaining 508 copied files, which contain another website’s visit but are not identical to its defended file.

#### No fake bursts.

In all 7,142 same-recording files, the defended file has exactly as many bursts as the undefended one, and every burst is the same size or larger. About 43% of bursts receive padding. The paper’s rule adds fake bursts whenever the decoy has more bursts than the page; here the decoy is cut off instead.

#### Which decoy was used.

For a sample of 300 same-recording files, I searched the undefended visits for a decoy that reproduces the defended burst list exactly under the one-way rule of Section 3.5. Five visits had no padding. A decoy was found for 177 (for 22 of them more than one candidate fit, and I took the first), and in 175 cases it belonged to a different website. For the remaining 118 no decoy was found among the 10,000 visits I searched; their decoys may be among the visits and websites I did not load. The matches confirm the padding rule, including the cut-off.

#### What this means for using the dataset.

Three consequences follow. First, the file name of a copied file is the decoy’s label, not the label of the visit inside it. Second, paired files are identical in every respect, including timing, which a real deployment could not achieve, since two different websites would still respond at different speeds; the public files therefore cannot show a timing leak. Third, the defense in the files is weaker than the paper’s rule in one specific way, the missing fake bursts, which leaves the number of bursts of the original visit visible.

## Attacker results on the public files

| **Train $`\rightarrow`$ test**                |  **kNN** | **LogReg** |
|:----------------------------------------------|---------:|-----------:|
| Undefended $`\rightarrow`$ undefended         |     77.1 |       72.1 |
| Defended $`\rightarrow`$ defended (aware)     | **40.4** |       40.1 |
| Undefended $`\rightarrow`$ defended (unaware) |     33.6 |       33.1 |
| Aware, same-recording files only              |     49.8 |       48.1 |

Test accuracy (%) on the 2,000 held-out visits, with file names as labels. kNN uses $`k=1`$ when trained on undefended visits and $`k=9`$ when trained on defended visits, both with $`p=1`$. The last row uses the 1,431 test visits that are same-recording files. {#tab:attacker}

Table 3 gives the final test results.

#### Main model against baseline.

kNN beats logistic regression on undefended traffic by five points (77.1% against 72.1%). My kNN is well below the 95% of the original attack, which uses thousands of features with learned weights; I use 38 features with equal weights. On defended traffic the two models are nearly tied (40.4% and 40.1%).

#### The defense on the public files.

The aware kNN attacker is right 40.4% of the time on the public defended files, about half its undefended accuracy. The paper reports 28% for its kNN attack and 41% and 44% for two other attacks on defended traffic, so my number is within the range the paper itself reports. The unaware attacker scores 33.6%, seven points lower: an evaluation that trains only on undefended traffic would understate the risk.

#### The copied files explain a nine-point gap.

The aware kNN attacker scores 49.8% on same-recording test files but only 16.7% (95 of 569) on copied test files. The audit explains this. A copied file is identical to a file with a different label, and for 456 of the 569 that identical file is in the training set, so the nearest neighbor carries the other website’s label. The overall 40.4% is a mix of the two groups. For an identical pair no classifier can do better than a coin flip, which is the defense working as designed; scoring well below 50% on them is a side effect of how kNN treats exact duplicates, not extra protection.

## Applying the padding rule as written

|          |              |           |         |          |             |
|:---------|:-------------|----------:|--------:|---------:|------------:|
|          |              | **Over-** |         | **Log-** |    **kNN,** |
| **Data** | **Decoys**   |  **head** | **kNN** |  **Reg** | **no time** |
| N        | –            |         0 |    77.1 |     72.1 |        75.1 |
| P        | unknown      |      30.3 |    40.4 |     40.1 |        36.9 |
| M1       | random       |      57.2 |    32.3 |     32.9 |        28.5 |
| M2       | random       |      75.5 |    25.1 |     28.3 |        19.8 |
| M1       | similar size |      50.3 |    63.9 |     63.3 |        55.9 |
| M2       | similar size |      62.8 |    49.2 |     52.9 |        16.4 |

Bandwidth overhead (%) and aware-attacker test accuracy (%) on each dataset. The last column is kNN without the total time feature. {#tab:defense}

Table 4 compares the datasets. In M2, I verified that all 10,000 visits have exactly the same burst list as their partner, under both pairings. Unlike the public files, my datasets keep every visit as its own file with its own duration.

#### Two-way padding lowers accuracy under both pairings.

With the decoys held fixed, changing one-way padding to two-way padding with fake bursts lowers logistic regression accuracy from 32.9% to 28.3% with random decoys and from 63.3% to 52.9% with similar-size decoys. kNN falls further, from 32.3% to 25.1% and from 63.9% to 49.2%, but part of that fall is the duplicate effect described above: in M2 every visit has a partner with an identical burst list and a different label, and that partner is in the training set for about 80% of test visits. At $`k=1`$, validation accuracy on M2 with random decoys is 14.3%, against 27.9% on M1. The logistic regression figures are the safer estimate of the benefit. The cost is 18 and 12 more points of bandwidth (57% to 76%, and 50% to 63%).

#### Decoy choice matters more than the padding rule.

Similar-size pairing is cheaper than random pairing but protects far less: with two-way padding, logistic regression scores 52.9% against 28.3%. The reason is what the attacker can learn. When each website has one fixed partner, two websites share one shape, and the attacker only has to choose between two. When every visit has a different random partner, a website no longer has a consistent shape at all. Random pairing is the stronger defense here, but it is not a realistic one: the paper pairs each page with one fixed decoy page, and my random pairing gives every visit of a website a different partner website.

#### Neither pairing matches the public files’ cost.

The public files cost 30.3% extra bandwidth; all four of my datasets cost 50% or more. Part of the difference is that the public files add no fake bursts. The rest suggests their decoys were chosen to keep padding small, as the paper describes, by a method better than my size ranking.

#### The 50% ceiling.

With fixed website partners and two-way padding, partners have identical burst lists, so an attacker that sees only bursts cannot do better than a coin flip between the two: 50%. kNN reaches 49.2% and logistic regression 52.9%. On 2,000 test visits, chance variation around 50% is about one point, so logistic regression is above that ceiling. That is possible only because the attacker sees more than bursts.

#### The time feature.

The extra information is the total time feature. Partners in M2 have identical burst lists, but each keeps the duration of its original recording, because my simulated padding does not change total time. Without that feature, kNN drops from 49.2% to 16.4% and logistic regression from 52.9% to 28.0%, both well below 50%. On the other defended datasets the time feature is worth between 3.5 and 8 points for kNN. The public files cannot show this effect for their identical pairs, because copies share the same timestamps.

#### Which features still leak.

Table 5 shows kNN accuracy using one feature group at a time. In all four datasets shown, the burst group is the strongest, and by itself scores 1.7 to 4.5 points higher than all 38 features together, so the other groups add noise as well as signal for an unweighted kNN; choosing a subset of features is an obvious improvement I did not pursue. The exception is M2 with similar-size decoys, where partners have identical bursts: there the burst group scores 17.8% and the general group, which contains total time, scores 41.9%. Burst *count* alone is weak (under 8% everywhere).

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

This is the most important limit. Neither the public defended files nor mine were recorded on a network running the defense. The paper states that burst molding was simulated after the data was collected, and the files show it: real cells keep their original timestamps, fake cells are inserted between them at evenly spaced times, and a defended visit ends at the same moment as the undefended one. In one example, a visit of 976 cells and its defended copy of 1,530 cells both end at 14.01 seconds. The paper assumes that fake cells inside a real burst add no delay, and says that fake bursts do; the public files contain no fake bursts, and my simulation gives fake bursts no extra time. Timing in all of these files is therefore not trustworthy. I do not report time overhead, and the contribution of the total time feature should be read as a property of the simulation.

#### Timing attacks are out of scope.

Rahman et al. (2020) showed that timing leaks a great deal about simulated Walkie-Talkie traffic. Two-way padding does nothing about that, and I do not claim it does.

#### Simple attackers.

My kNN reaches 77% on undefended traffic where published attacks reach 95% to 98%. A stronger attacker would likely score higher on every dataset, so the comparisons between datasets are more meaningful than the absolute numbers. kNN is also misled by exact duplicates, as described above.

#### Closed world, one split.

The attacker only has to choose among 100 known websites, and final numbers come from a single train/test split. Differences of a point or two should not be over-read.

#### Decoy pairing.

Neither of my pairings is the paper’s. Similar-size pairing uses fixed website partners, as the paper does, but ranks by size instead of searching for the least padding, and it pairs the 100 websites with each other, where the paper pairs sensitive pages with separate non-sensitive ones.

#### The audit is partial.

The check for fake bursts covers the same-recording files only, the decoy search found a decoy for 177 of 300 sampled visits, and 508 copied files are not fully explained.

# Conclusion

I set out to reproduce a before-and-after result for the Walkie-Talkie defense with models from an introductory course. On the authors’ public defended files, a hand-written kNN attacker falls from 77.1% to 40.4%, and a logistic regression baseline from 72.1% to 40.1%. The padding roughly halves the accuracy of these two simple attackers on simulated data, and the numbers are within the range the paper reports across attacks.

Looking inside the files changed how I read those numbers. The public dataset merges each pair by saving one padded visit under both websites’ names, so 29% of the defended files are not the visit their name suggests, and it never adds fake bursts. Accuracy on the files that are their own recording is 49.8%, nine points higher than the overall figure. Applying the paper’s rule in my own implementation lowers accuracy compared with one-way padding, at 12 to 18 points more bandwidth, and the choice of decoys matters more than the rule: random partners left logistic regression at 28.3%, fixed partners of similar size at 52.9%.

The lesson I take from this is to check what a dataset’s “before” and “after” files actually contain before comparing them. The natural next steps are to choose decoys by least padding as the paper does, to select features instead of using all 38, and to test on traffic recorded with the defense running, where timing can be measured honestly.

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
