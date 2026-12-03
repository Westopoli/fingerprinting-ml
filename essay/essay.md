<!-- Editing copy of the essay (version 5: after the staged refinement, 2026-12-03).
     Made from main.tex by pandoc. Edit the words here; main.tex is the version that gets
     submitted, and your edits will be copied back into it. Leave numbers, tables and
     citations as they are unless one is wrong. -->

# Do the Public Walkie-Talkie Files Implement the Defense as Described? A Small Reproduction with k-Nearest Neighbors

Westley Yarlott · University of South Florida · (email)

## Abstract

Website fingerprinting lets an eavesdropper guess which website a Tor user is visiting from the pattern of encrypted traffic alone. Walkie-Talkie is a defense that pads a visit so that it looks like a visit to a second, decoy website. I reproduce its evaluation using the authors’ public dataset, a hand-written k-nearest-neighbors (kNN) attacker, and a logistic regression baseline, and I examine how the public defended files were built. The files implement the paper’s padding rule only in part. Bursts, runs of cells in one direction, are padded, but no whole fake burst is added in any file I could check. 2,858 of the 10,000 defended files hold another website’s padded visit, and 2,350 of those are exact copies that make a pair of files identical. For at least 2,630 other visits, the decoy’s own file is not padded to match. On these files the two attackers fall from 77.1% and 72.1% accuracy to 40.4% and 40.1%. With my own implementation and one fixed decoy website for each website, adding the paper’s fake bursts lowers logistic regression accuracy from 63.3% to 52.9% for 12 more points of bandwidth overhead, and how decoys are chosen changes accuracy more than the padding rule does. All results are for simulated padding, in which timing cannot be trusted.

# Introduction

Tor hides what a user sends and who they are talking to, but it does not hide *how much* is sent or *in which direction*. An eavesdropper on the user’s own network, such as an internet provider, can record that pattern and compare it against patterns collected in advance from known websites. This is a website fingerprinting attack, and with machine learning it has identified which of 100 known pages a user visited in 91% of visits (Wang et al. 2014).

Walkie-Talkie (Wang and Goldberg 2017) is a defense designed to stop this cheaply. It makes a visit to one page look the same as a visit to a second, decoy page by adding fake traffic to both until they match. Traffic travels in fixed-size units called cells, and a run of cells in one direction is a *burst*. The padding adds fake cells to bursts and, when one visit has fewer bursts than the other, whole fake bursts. If two pages look identical, the paper argues, no attacker can pick the right one more than half the time. The paper reports that the kNN attack of Wang et al. (2014) falls from 95% to 28% accuracy at a bandwidth cost of about 31%, and the authors published the traffic they used.

This project started as a replication of that before-and-after comparison with models from an introductory machine learning course. While checking the data, I found that the public defended files differ from the paper’s description in ways that affect how they can be used, and the project became a question: *does the public dataset deliver the defense the paper describes, and what happens when the described rule is applied exactly?*

The public files deliver that defense only in part. In the 7,142 files I could check, every burst is the same size as in the undefended file or larger, which is what the paper’s padding does, but no fake burst is added. Across files, 2,350 pairs are made identical by saving one padded visit under both websites’ names, and for at least 2,630 other visits the decoy’s own file is not padded to match. On the second half of the question, adding the paper’s fake bursts in my own implementation lowers logistic regression accuracy from 63.3% to 52.9% when each website has one fixed decoy website, for 12 more points of bandwidth.

My contributions are:

- **An audit of the public defended dataset.** It gives the counts above and finds that 2,858 of the 10,000 defended files hold a different website’s padded visit (Section 4.2).

- **A reproduction with simple models.** A hand-written kNN attacker reaches 77.1% on undefended traffic and 40.4% on the public defended files when it trains on defended traffic. Training only on undefended traffic gives 33.6% (Section 4.4).

- **A controlled comparison of the padding rule and of decoy choice.** With my own implementation and the same decoys in both cases, adding the paper’s fake bursts lowers accuracy compared with padding without them, under both ways of choosing decoys that I tried, at 12 to 18 points more bandwidth. The choice of decoys changes accuracy more than the padding rule does (Section 4.5).

Anyone reproducing the paper from the public files should know how those files were made, because the way they were made changes what the file names mean and what the timing can show. This project contributes no new attack or defense. Its accuracies on defended traffic are in the same range as the 41% and 44% that the paper’s own table reports for two other attacks, so my results do not contradict the paper’s.

# Related Work

#### Attacks.

Wang et al. (2014) introduced the kNN attack this project is modeled on. The attack describes each visit with close to 4,000 hand-designed features, such as total size, the order of sent and received packets, and burst lengths, and learns a weight for each feature. k-fingerprinting (Hayes and Danezis 2016) uses 150 summary features, reports that the 30 most important give nearly the same accuracy, and ranks the features by importance. I take my summary statistics from that list. Later attacks replaced hand-designed features with deep learning. Deep Fingerprinting (Sirinam et al. 2018) feeds the raw sequence of directions to a convolutional network and reports over 98% accuracy on undefended Tor traffic. Tik-Tok (Rahman et al. 2020) adds packet timing to that input.

#### Defenses.

Early defenses such as Tamaraw (Cai et al. 2014) send traffic at a constant rate, which is effective but costly in both bandwidth and delay. WTF-PAD (Juarez et al. 2016) lowers the cost by adding padding only when there is an unusually long gap in the traffic. Walkie-Talkie (Wang and Goldberg 2017) makes the browser send only after the website has finished answering (half-duplex), so a visit becomes a list of burst sizes, and those bursts are then padded to match a decoy page. FRONT (Gong and Wang 2020) later showed that random padding concentrated at the start of a visit can protect without any added delay.

#### Critiques of Walkie-Talkie.

Follow-up work has questioned how well Walkie-Talkie holds up outside its original evaluation. Sirinam et al. (2018) report that their attack reaches 49.7% against it, close to the 50% limit, and 87.2% when each visit’s decoy is chosen at random instead of in fixed symmetric pairs. Rahman et al. (2020) show that timing, which burst padding does not hide, identifies most visits in simulated Walkie-Talkie traffic: 73% with raw timing, 81% with their timing features, and 97% when timing is combined with direction. They also point out that the timestamps of simulated fake packets are “essentially arbitrary,” and on Walkie-Talkie traffic they collected over the live Tor network, timing gave no gain over direction.

#### Later implementations.

Wang and Goldberg (2017) describe a variant in their appendix, Random-WT, which pads real bursts and adds fake bursts at random without using a decoy. Gong et al. (2021) made the first full implementation of Random-WT, and Deep Fingerprinting still reached 91% against that implementation. Mathews et al. (2023) re-evaluate nine recent low-overhead defenses and find that a number of them protect less than originally reported.

#### Where this project fits.

The studies above that test Walkie-Talkie collect or generate their own traffic. I could not find a published audit of what the original authors’ public defended files contain, although those files are the starting point for anyone reproducing the paper. This project examines those files directly, using models simple enough to implement by hand.

# System Design

All figures and tables in Section 4 are produced by two scripts, `run.py` and `run_defense.py`. Two further scripts produce the decoy search of Section 4.2 and the check of gradient steps in Section 4.3. The models, preprocessing, and defense are written from scratch in numpy. scikit-learn is used only for two helper functions that split the data.

## Data

I use two public files from the Walkie-Talkie authors (Wang n.d.): undefended visits recorded with a half-duplex browser, and a defended version, described on the dataset page as the visits “after fake cells have been added to merge cell sequences.” Section 4.2 examines how far that description holds.

Each visit is one text file. Each line is one Tor cell, a fixed 512-byte unit, with two values: the time in seconds since the visit began, and the direction ($+1$ sent by the browser, $-1$ sent by the website). A visit is a table of shape (number of cells) $\times$ 2. Because every cell is the same size, the files carry no size column, and the amount of data is the number of lines.

The undefended file holds 108 websites with 100 to 112 visits each, and the defended file holds 100 websites with exactly 100 visits each. I keep the 10,000 visits that appear in both, so every website has 100 visits and the classes are balanced. The undefended file also holds 10,399 visits that the dataset page calls open-world, which I use only in the decoy search of Section 4.2.

## Features

kNN and logistic regression need every example to be a list of numbers of the same length, but visits range from 51 to about 49,000 cells. I summarize each visit as 38 numbers in five groups:

- **General (5):** total cells, cells sent, cells received, fraction sent, total time.

- **Ordering (4):** mean and standard deviation of the positions of sent cells in the visit, and the same for received cells.

- **Concentration (4):** the number of sent cells in each block of 30 cells, summarized by mean, standard deviation, median, and maximum.

- **Bursts (5):** a burst is a run of cells in the same direction. I record the number of sent bursts and the mean and maximum size of sent and of received bursts.

- **Opening (20):** the direction of each of the first 20 cells.

The groups follow Wang et al. (2014), with the long per-packet lists replaced by summary statistics from Hayes and Danezis (2016), whose ranking places the mean and standard deviation of packet ordering among the 13 most important features. I leave out the unique-packet-length features of Wang et al. (2014), about 3,000 of their 4,000, which carry no information when all cells are the same size. The burst definition is the one Walkie-Talkie pads.

## Split and preprocessing

I hold out 20 visits per website (2,000 in total) as a test set and never use it for any decision. The other 8,000 visits are the training set, which gives tables of shape $8{,}000\times38$ and $2{,}000\times38$ before outlier removal. Model settings (hyperparameters) are chosen by 10-fold cross-validation inside the training set. The training set is cut into ten equal parts with the same number of visits per website, and each part is used once as the validation set while the other nine are used for training.

Two preprocessing steps are fitted on training data only and then applied unchanged to validation and test data:

- **Outlier removal.** Within each website, a training visit is dropped if its total cell count falls outside $[Q_1 - 1.5\,\mathrm{IQR},\; Q_3 + 1.5\,\mathrm{IQR}]$, where $Q_1$ and $Q_3$ are the website’s quartiles of that count and $\mathrm{IQR} = Q_3 - Q_1$. The rule removes about 9% of training visits: unusually short ones, which are likely failed loads, and unusually long ones. Test visits are never removed, so the test score is not flattered.

- **Scaling.** Each feature is z-scored, $(x-\mu)/\sigma$, so that features measured in thousands of cells do not swamp features measured in single digits when distances are computed.

I also measured the Pearson correlation between every pair of features and tested whether dropping near-duplicates helps (Section 4.3).

## Models

#### k-nearest neighbors (main model).

To classify a visit, the model finds the $k$ training visits with the smallest Minkowski distance, $D(x,y) = \left(\sum_i |x_i-y_i|^p\right)^{1/p}$, and predicts the most common website among them. Ties go to the closest neighbor. The settings to choose are $k$ and $p$ ($p=1$ is Manhattan distance and $p=2$ is Euclidean distance). kNN has no penalty term. Its $k$ plays that role, since a larger $k$ gives a simpler decision rule.

#### Logistic regression (baseline).

The baseline is logistic regression with L2 regularization, a penalty on large weights, trained by gradient descent. Because there are 100 websites, I train one yes-or-no model per website and predict the website whose model is most confident (one-vs-all). The setting to choose is the penalty strength $\lambda$. I use a learning rate of 1.0 on z-scored features and 20,000 gradient steps, a limit set by running time (Section 4.3).

## The defense

Walkie-Talkie treats a visit as its list of burst sizes. To hide page $A$ behind decoy $B$, each burst is padded with fake cells up to the larger of the two: $\hat b_i = \max(b^{A}_i, b^{B}_i)$. I implement two versions of this rule.

- **Two-way padding (the paper’s rule).** Both $A$ and $B$ are padded to the same list. If one has fewer bursts, it receives fake bursts until the lengths match. For example, $[5,2]$ and $[3,8,4]$ both become $[5,8,4]$.

- **One-way padding.** Only $A$ is padded, the decoy is cut off at $A$’s burst count, and no fake bursts are added. $[5,2]$ with decoy $[3,8,4]$ becomes $[5,8]$.

In my datasets each visit’s decoy is its *partner*, and partners are mutual: if $B$ is the decoy for $A$, then $A$ is the decoy for $B$. Partners are chosen in two ways. *Random pairing* gives every visit one partner visit from a different website, so one website’s visits are spread over many partner websites. *Similar-size pairing* ranks the 100 websites by their median cell count and pairs neighbors in that ranking, so each website has one fixed partner of similar size and visit $n$ of one is paired with visit $n$ of the other. Similar-size pairing is my simplified stand-in for the paper’s method, which pairs each sensitive page one-to-one with the non-sensitive decoy that needs the least padding.

Because partners are mutual, one-way padding is applied to both visits of a pair. After $[5,2]$ becomes $[5,8]$, its partner $[3,8,4]$ becomes $[5,8,4]$. The two files then agree on every burst both have and differ only in the bursts that one has and the other lacks. Section 4.2 shows that this padding step reproduces 3,957 of the public defended files exactly. The public files handle the second visit of a pair in other ways (Section 4.2).

Together with the public files this gives four kinds of dataset, summarized in Table 1. The comparison that isolates the padding rule is M1 against M2 under the same pairing. They use the same recordings and the same partners, and an M2 file is the M1 file plus fake bursts, so the two differ only in whether fake bursts are added.

| **Name** | **What it is**                            |
|:---------|:------------------------------------------|
| N        | Undefended visits (public)                |
| P        | Public defended files                     |
| M1       | N with my one-way padding                 |
| M2       | N with my two-way padding and fake bursts |

The four datasets. M1 and M2 share the same partners. {#tab:datasets}

# Evaluation

## Setup

All experiments ran on an Apple M1 Pro laptop with 16 GB of memory, using Python 3.13 and numpy 2.5. The two main scripts take under two hours in total, most of it logistic regression training. The check of gradient steps runs separately and takes several hours.

Because every website has the same number of visits, I report plain accuracy. Random guessing scores 1%. For the defense I also report *bandwidth overhead*, the number of fake cells divided by the number of real cells. I do not report time overhead, for a reason given in Section 4.6.

The attacker is evaluated in two ways. An *unaware* attacker trains on undefended visits and is tested on defended ones. An *aware* attacker trains and tests on defended visits. The defense is public, so anyone can collect defended examples, and the aware attacker is the realistic one. The original paper runs cross-validation on its defended dataset, so it most likely evaluates an aware attacker as well. I use the aware attacker as the main number and report the unaware one to show how much it differs.

## Auditing the public defended files

#### Most defended files are their own recording, padded.

If a defended file is an undefended recording with fake cells inserted, every timestamp of the original must still appear in it. I tested that condition for all 10,000 pairs of files with the same name, comparing the timestamps exactly. In 7,142 pairs every timestamp is found, and in the other 2,858 fewer than 2% are found. I call the first group *same-recording* files and the second *copied* files.

#### The copied files are another website’s padded visit.

For every one of the 2,858 copied files, I found an undefended visit to a *different* website whose timestamps all appear in it. In 2,350 cases the copied file is byte-for-byte identical to that other visit’s own defended file. In total, 4,700 of the 10,000 defended files form 2,350 identical pairs, each stored under two websites’ names. The identical pairs match the dataset page’s description, fake cells “added to merge cell sequences.” A pair is merged by padding one visit and saving the result under both names, and the other visit’s own recording appears in neither file. I could not explain the remaining 508 copied files, which contain another website’s visit but are not identical to its defended file.

#### No fake bursts.

In all 7,142 same-recording files, the defended file has exactly as many bursts as the undefended one, and every burst is the same size or larger. About 43% of bursts receive padding. The paper’s rule adds fake bursts whenever the decoy has more bursts than the page. In these files the decoy is cut off at the visit’s burst count.

#### Searching for each file’s decoy.

For every same-recording file, I searched for a visit that reproduces the defended burst list exactly when used as the decoy under the one-way rule of Section 3.5. 66 of the 7,142 files have no padding. For 3,957 of the other 7,076, a decoy was found among the 10,000 undefended visits (for 3,701 of them exactly one visit fit), and in 3,924 cases it belonged to a different website. In 1,392 cases the decoy has more bursts than the visit, and the defended file still has the visit’s burst count, which confirms the cut-off. For 3,111 files no decoy was found. Searching the 1,760 undefended visits I do not use and the 10,399 open-world visits as well explained only 8 more files. I do not know how those 3,111 files were padded.

#### Some pairs are merged and others are not.

Of the 2,329 padded files that have an identical copy under another name, the visit that the other name belongs to is itself a matching decoy in 1,287. In those 1,287 pairs one visit is padded toward the other and the result is saved under both names. 2,644 other files have an identified decoy but no identical copy. In 2,630 of them the decoy’s own defended file has a different burst list, so that pair was not made to match.

#### Consequences for using the dataset.

The names, the timing and the overhead of these files cannot be taken at face value. Every file is scored against the website in its file name, which I call its label, and for a copied file that label is the decoy’s website, not the website of the visit inside it. The two files of an identical pair are byte-for-byte identical, including timing. A real deployment could not achieve that, since two different websites would still respond at different speeds, so the public files cannot show a timing leak. The bandwidth overhead of the files contains no fake-burst cells, and where the decoy’s file was not made to match, the two files of a pair still differ.

## Choosing the settings

Settings are chosen on training visits only, first on the undefended data and then on the public defended files.

*[Figure: kNN training and validation accuracy from 10-fold cross-validation on undefended visits, for each <em>k</em> and both distance types.]*

#### kNN.

The best setting on undefended data is $k=1$, $p=1$. I tried every combination of $k \in \{1,3,\dots,15\}$ and $p \in \{1,2\}$ (Figure 1). Manhattan distance beat Euclidean distance at every $k$, and validation accuracy fell as $k$ grew, from 78.1% at $k=1$ to 70.6% at $k=15$. A likely reason $k=1$ wins is that repeated loads of the same website give similar feature values, so the single closest visit is usually the right website.

Training accuracy at $k=1$ is 100% by construction, since every training visit is its own nearest neighbor, so the gap at $k=1$ says nothing. No value of $k$ brings training and validation accuracy close together (81.2% against 70.6% at $k=15$), so I choose by validation accuracy.

On the public defended data the same search chooses $k=9$ (39.1% validation, against 30.4% at $k=1$). A likely reason is the identical pairs found in Section 4.2. At $k=1$ the nearest neighbor of such a file is often its copy, which carries the other website’s label. I therefore tune $k$ and $p$ separately for each dataset.

#### Preprocessing checks.

With $k=1$, $p=1$, I re-ran cross-validation with one step changed at a time (Table 2). No change improved accuracy. Outlier removal and scaling each make a difference of under one point, which is too small to call a real gain. I keep them because they are standard practice and do no harm. Dropping highly correlated features lowered accuracy, so all 38 are kept.

| **Variant**                       | **Validation** |
|:----------------------------------|---------------:|
| All steps on, 38 features         |       **78.1** |
| Without outlier removal           |           77.9 |
| Without z-score scaling           |           77.3 |
| Drop 5 features with $|r|>0.95$ |           77.5 |
| Drop 7 features with $|r|>0.90$ |           75.7 |

Preprocessing checks: kNN validation accuracy (%), 10-fold cross-validation. {#tab:pipeline}

#### Logistic regression.

No penalty gave the best validation accuracy. Across $\lambda \in \{0, 0.01, 0.1, 1, 10\}$ it was 72.8% at $\lambda=0$ and fell to 63.0% at $\lambda=10$ (Figure 2). Training accuracy fell alongside it, from 83.7% to 72.4%. If the penalty were curing overfitting, it would lower training accuracy while raising validation accuracy. That does not happen at any $\lambda$ I tried. A gap of nine to eleven points between training and validation remains at every $\lambda$, so the model does not generalize perfectly, but the penalty does not close that gap.

The number of gradient steps mattered more than $\lambda$. With 1,000 steps the model reached 63.8% validation accuracy. To see how far longer training goes, I trained on the same 10 folds for up to 160,000 steps with $\lambda \in \{0, 0.1, 1\}$. With no penalty, validation accuracy was 71.2%, 72.8%, 73.7%, 74.6% and 75.4% after 10,000, 20,000, 40,000, 80,000 and 160,000 steps. It was still rising at the end, but by less than two points per doubling. With $\lambda=1$ it stops improving by 40,000 steps, at 70.2%, so no penalty is best at every length. I use 20,000 steps, a limit set by running time, so the baseline is understated by at least 2.6 points of validation accuracy. kNN (78.1%) stays ahead even at 160,000 steps.

*[Figure: Logistic regression training and validation accuracy for each penalty strength <em>λ</em> (20,000 gradient steps).]*

## Attacker results on the public files

| **Train $\rightarrow$ test**                |  **kNN** | **LogReg** |
|:----------------------------------------------|---------:|-----------:|
| Undefended $\rightarrow$ undefended         |     77.1 |       72.1 |
| Defended $\rightarrow$ defended (aware)     | **40.4** |       40.1 |
| Undefended $\rightarrow$ defended (unaware) |     33.6 |       33.1 |
| Aware, same-recording files only              |     49.8 |       48.1 |

Test accuracy (%) on the 2,000 held-out visits, with file names as labels. kNN uses $k=1$ when trained on undefended visits and $k=9$ when trained on defended visits, both with $p=1$. The last row uses the 1,431 test visits that are same-recording files. {#tab:attacker}

#### Main model against baseline.

kNN beats logistic regression on undefended traffic by five points (77.1% against 72.1%; Table 3). On defended traffic the two models are nearly tied (40.4% and 40.1%).

#### The defense on the public files.

The aware kNN attacker is right 40.4% of the time on the public defended files, about half its undefended accuracy. The unaware attacker scores 33.6%, seven points lower, so an evaluation that trains only on undefended traffic would understate the risk.

#### Comparison with the paper.

On undefended traffic my kNN is below the 95% of the original attack, which uses thousands of features with learned weights, where mine uses 38 features with equal weights. On defended traffic the paper reports 28% for its kNN attack, 41% for k-fingerprinting and 44% for an SVM attack, so my number is within the range the paper itself reports. The closest comparison is k-fingerprinting, because my summary statistics are taken from it. The paper gives it 86% on undefended and 41% on defended traffic, against my 77.1% and 40.4%. Against the paper’s kNN, mine is stronger on defended traffic (40.4% against 28%) although it is weaker on undefended traffic. I cannot explain that difference from the files. The total time feature accounts for 3.5 points of it.

#### The copied files explain a nine-point gap.

The aware kNN attacker scores 49.8% on same-recording test files but 16.7% (95 of 569) on copied test files. A copied file holds a visit to a different website than its file name says, and kNN recognizes that website. For 318 of the 569, its answer is the website of the visit inside the file, which counts as wrong. 458 of the 569 also have an identical copy under the other website’s name, and for 365 of them that copy is in the training set. The overall 40.4% is a mix of the two groups. For an identical pair no attacker can do better than a coin flip. A coin flip is the result the defense aims for, reached here by copying a file. Accuracy below 50% on the copied files is an effect of the file names and adds no protection.

## Applying the padding rule as written

|          |              |           |         |          |             |
|:---------|:-------------|----------:|--------:|---------:|------------:|
|          |              | **Over-** |         | **Log-** |    **kNN,** |
| **Data** | **Partners** |  **head** | **kNN** |  **Reg** | **no time** |
| N        | –            |         0 |    77.1 |     72.1 |        75.1 |
| P        | unknown      |      30.3 |    40.4 |     40.1 |        36.9 |
| M1       | similar size |      50.3 |    63.9 |     63.3 |        55.9 |
| M2       | similar size |      62.8 |    49.2 |     52.9 |        16.4 |
| M1       | random       |      57.2 |    32.3 |     32.9 |        28.5 |
| M2       | random       |      75.5 |    25.1 |     28.3 |        19.8 |

Bandwidth overhead (%) and aware-attacker test accuracy (%) on each dataset. The last column is kNN without the total time feature. {#tab:defense}

The public files cannot show what the paper’s full rule changes compared with the padding step found in them. I cannot rebuild them with the full rule, because their decoys are unknown for 3,111 visits, so I pad the undefended visits myself, hold the partners fixed, and change only whether fake bursts are added (Table 4). I treat fixed partner websites (similar-size pairing) as the main case, because the paper also gives each page one fixed decoy, and random partners as the contrast. In M2, I verified that all 10,000 visits have the same burst list as their partner, under both pairings. Unlike the public files, my datasets keep every visit as its own file with its own duration.

#### Two-way padding lowers accuracy under both pairings.

With the partners held fixed, changing one-way padding to two-way padding lowers logistic regression accuracy from 63.3% to 52.9% with similar-size partners and from 32.9% to 28.3% with random partners. The cost is 12 and 18 more points of bandwidth (50% to 63%, and 57% to 76%). The two datasets differ only in the fake bursts (Section 3.5). Without fake bursts the partner with more bursts keeps its extra bursts unmatched, so the two files differ in total cells and in burst sizes as well as in burst count. kNN falls further, from 63.9% to 49.2% and from 32.3% to 25.1%, but part of that fall comes from near-duplicates. In M2 every visit has a partner with an identical burst list and a different label, and that partner is in the training set for about 80% of test visits. At $k=1$, validation accuracy on M2 with random partners is 14.3%, against 27.9% on M1. The logistic regression figures are the safer estimate of the benefit.

#### Partner choice matters more than the padding rule.

Similar-size pairing is cheaper than random pairing but protects less. With two-way padding, logistic regression scores 52.9% with similar-size partners and 28.3% with random partners. When each website has one fixed partner, the two websites produce the same burst lists, and the attacker only has to choose between the two. When every visit has a different random partner, a website’s burst lists are mixed with those of many other websites and no longer follow one pattern. Random pairing protects better here, but it is the less realistic arrangement, because the paper pairs each page with one fixed decoy page and my random pairing gives every visit of a website a different partner website.

#### Neither pairing matches the public files’ cost.

The public files cost 30.3% extra bandwidth, and all four of my datasets cost 50% or more. Fake bursts do not explain the gap, because M1 adds none and still costs 50.3% with similar-size partners. The public decoys were probably chosen to keep padding small, as the paper describes, by a method better than my size ranking.

#### Simulated timing and the 50% limit.

With fixed website partners and two-way padding, partners have identical burst lists, so an attacker that sees only bursts cannot do better than a coin flip between the two, which is 50%. kNN reaches 49.2% and logistic regression 52.9%. On 2,000 test visits, chance variation around 50% is about one point, so logistic regression is above that limit. The extra information is total time, because in my simulation each visit keeps the duration of its own recording. Without that feature, kNN drops from 49.2% to 16.4% and logistic regression from 52.9% to 28.0%, both below 50%. On the other defended datasets the time feature is worth between 3.5 and 8 points for kNN.

In the public files an identical pair shares every timestamp, so there is no timing difference to find. Both outcomes are effects of adding the padding after the visits were recorded. On a real network partners would differ in timing in ways that neither dataset shows, so neither number says what a deployed defense would leak.

#### Burst features leak the most.

With one feature group at a time (Table 5), the burst group is the strongest in all four datasets shown, and by itself scores 1.7 to 4.5 points higher than all 38 features together. The other groups therefore add noise as well as signal for an unweighted kNN. Choosing a subset of features is an improvement I did not pursue. The exception is M2 with similar-size partners, where partners have identical bursts. There the burst group scores 17.8% and the general group, which contains total time, scores 41.9%. Burst *count* alone is weak (under 8% on all six datasets).

| **Feature group** | **N** | **P** | **M1** | **M2** |
|:------------------|------:|------:|-------:|-------:|
| General (5)       |  57.0 |  25.9 |   22.1 |   18.9 |
| Ordering (4)      |  60.5 |  25.8 |   17.2 |   13.0 |
| Concentration (4) |  30.8 |  13.1 |   11.0 |    8.8 |
| Bursts (5)        |  78.8 |  42.4 |   36.8 |   27.0 |
| Opening (20)      |  10.6 |   5.9 |    3.9 |    3.0 |
| All 38            |  77.1 |  40.4 |   32.3 |   25.1 |

Aware kNN test accuracy (%) using one feature group at a time (random pairing for M1 and M2). Each column uses the $k$ and $p$ tuned for that dataset with all features. {#tab:groups}

## Limitations

#### The padding is simulated.

Neither the public defended files nor mine were recorded on a network running the defense. The paper states that the padding was simulated after the data was collected, and the same-recording files show it. Real cells keep their original timestamps, fake cells are inserted between them at evenly spaced times, and a defended visit ends at the same moment as the undefended one. In one example, a visit of 976 cells and its defended copy of 1,530 cells both end at 14.01 seconds. The paper assumes that fake cells inside a real burst add no delay, and says that fake bursts do. The public files I could check contain no fake bursts, and my simulation gives fake bursts no extra time. Timing in all of these files cannot be trusted. For that reason I report no time overhead, and the contribution of the total time feature should be read as a property of the simulation.

#### Timing attacks are out of scope.

Rahman et al. (2020) showed that timing identifies most visits in simulated Walkie-Talkie traffic but adds nothing on traffic they collected with the defense running. My padding is simulated, so I make no claim about what timing reveals.

#### Simple attackers.

My kNN reaches 77% on undefended traffic where published attacks reach 95% to 98%. A stronger attacker would likely score higher on every dataset, so the comparisons between datasets are more meaningful than the absolute numbers. kNN is also misled by files that are identical or nearly identical but carry different labels (Sections 4.3 and 4.5).

#### Closed world, one split.

The attacker only has to choose among 100 known websites, and final numbers come from a single train/test split. Differences of a point or two should not be over-read.

#### Pairing.

Neither of my pairings is the paper’s. Similar-size pairing uses fixed website partners, as the paper does, but ranks by size instead of searching for the least padding, and it pairs the 100 websites with each other, where the paper pairs sensitive pages with separate non-sensitive ones.

#### The audit is partial.

The check for fake bursts covers the same-recording files only, no decoy was found for 3,111 of them, and 508 copied files are not fully explained.

# Conclusion

The public Walkie-Talkie files implement the paper’s padding rule only in part. No fake burst is added in any of the 7,142 files I could check. 2,350 pairs are made identical by saving one padded visit under both websites’ names. In all, 29% of the defended files hold a visit to a different website than their file name says. For at least 2,630 other visits, the decoy’s own file is not padded to match.

On these files both attackers lose about half their accuracy, but that figure mixes two kinds of file. A hand-written kNN attacker falls from 77.1% to 40.4%, and a logistic regression baseline from 72.1% to 40.1%. These numbers are for simulated data and are within the range the paper reports across attacks. But accuracy on the files that are their own recording is 49.8%, nine points higher than the overall figure.

Adding the paper’s fake bursts in my own implementation lowers accuracy compared with one-way padding, at 12 to 18 points more bandwidth. The choice of decoys matters more than the rule. With two-way padding, logistic regression scores 52.9% with fixed partners of similar size and 28.3% with random partners.

Anyone comparing a dataset’s “before” and “after” files should first check what the files contain. The next steps are to choose decoys by least padding as the paper does, to select features instead of using all 38, and to test on traffic recorded with the defense running, where timing can be measured.

# Acknowledgments

This essay and the project code were written with the help of an AI assistant (Claude, by Anthropic) under my direction, and I am responsible for the methods, the results and the wording.

# References

Cai, Xiang, Rishab Nithyanand, Tao Wang, Rob Johnson, and Ian Goldberg. 2014. “A Systematic Approach to Developing and Evaluating Website Fingerprinting Defenses.” *ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 227–38.

Gong, Jiajun, and Tao Wang. 2020. “Zero-Delay Lightweight Defenses Against Website Fingerprinting.” *29th USENIX Security Symposium*, 717–34.

Gong, Jiajun, Wuqi Zhang, Charles Zhang, and Tao Wang. 2021. “WFDefProxy: Modularly Implementing and Empirically Evaluating Website Fingerprinting Defenses.” *arXiv Preprint arXiv:2111.12629*.

Hayes, Jamie, and George Danezis. 2016. “k-fingerprinting: A Robust Scalable Website Fingerprinting Technique.” *25th USENIX Security Symposium*, 1187–203.

Juarez, Marc, Mohsen Imani, Mike Perry, Claudia Diaz, and Matthew Wright. 2016. “Toward an Efficient Website Fingerprinting Defense.” *European Symposium on Research in Computer Security (ESORICS)*, 27–46.

Mathews, Nate, James K. Holland, Se Eun Oh, Mohammad Saidur Rahman, Nicholas Hopper, and Matthew Wright. 2023. “SoK: A Critical Evaluation of Efficient Website Fingerprinting Defenses.” *IEEE Symposium on Security and Privacy (S&P)*, 969–86.

Rahman, Mohammad Saidur, Payap Sirinam, Nate Mathews, Kantha Girish Gangadhara, and Matthew Wright. 2020. “Tik-Tok: The Utility of Packet Timing in Website Fingerprinting Attacks.” *Proceedings on Privacy Enhancing Technologies* 2020 (3): 5–24.

Sirinam, Payap, Mohsen Imani, Marc Juarez, and Matthew Wright. 2018. “Deep Fingerprinting: Undermining Website Fingerprinting Defenses with Deep Learning.” *ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 1928–43.

Wang, Tao. n.d. *Website Fingerprinting Data Sets*. <a href="https://www.cs.sfu.ca/~taowang/wf/data/" class="uri">Https://www.cs.sfu.ca/~taowang/wf/data/</a>.

Wang, Tao, Xiang Cai, Rishab Nithyanand, Rob Johnson, and Ian Goldberg. 2014. “Effective Attacks and Provable Defenses for Website Fingerprinting.” *23rd USENIX Security Symposium*, 143–57.

Wang, Tao, and Ian Goldberg. 2017. “Walkie-Talkie: An Efficient Defense Against Passive Website Fingerprinting Attacks.” *26th USENIX Security Symposium*, 1375–90.
