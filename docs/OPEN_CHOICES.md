# Choices the paper leaves open

Every value below is marked `[open]` in `config/config.yaml`. The paper describes the step but does not give the
detail, so a choice was made for this implementation. Change the values there; nothing is fixed in the code.

## Data

**The 35 layers.** The paper gives the total, the 11 Sentinel-2 layers from three dates, the three flood layers
and the 14 groups of Figure 6. The remaining breakdown is not listed. Here it is:

| Source | Layers |
|---|---|
| Sentinel-2 (11) | six composite bands, NDVI on each of three dates, composite NDWI and NDBI |
| LiDAR DEM (5) | elevation, slope, sine and cosine of aspect, flow accumulation |
| Land cover (10) | one indicator per aggregate class |
| Rivers (3), roads (3) | proximity, density within 250 m and within 1 km |
| Flood vectors (3) | Flood Zone 3, Flood Zone 2, future scenario |

The near-infrared and shortwave bands are placed in the group `RGB`, because Figure 6 has no other group for
bands. **Leeds has 32 layers**, but the paper does not say which three are absent. Three land-cover classes that
are not expected inland are left out here. The number of principal components follows from the 99.9% variance
rule and your data, so it can differ from 16.

**Pixels outside the EA risk polygons** are labelled Negligible.

**Cloud mask.** Scene classification classes 0, 1, 3, 8, 9 and 10. Pixels that are clouded on every date take the
value of the nearest clear pixel.

## Fairness

**ZPR tolerance.** Equation 3 needs a threshold that the paper does not state. It is set to 0.05. ZPR depends
directly on this value.

**Oversampling rule.** Wards below the mean coverage ratio are raised to the mean, as the paper says. The class
quotas of 25% must hold at the same time, so the ward by class table is found with iterative proportional
fitting.

**Wards with few High Risk test pixels** (fewer than five) are left out of sEOD.

## Generative training

**Layer widths** are 256 for all hidden layers.

**sEOD penalty.** A detection rate has no gradient. The penalty uses the mean probability that the
discriminator gives to the real records of each ward.

**DP-SGD unit.** Each sampled record is paired with one generated sample, and their joint gradient is clipped.
Equation 5 therefore bounds the full contribution of a record.

**Synthetic positions.** The generator of Table 1 has no location input, but the synthetic GGI and the Spatial
Attribution Consistency need one. Each synthetic sample is placed in the 50 m cell of the nearest training record
of its class. These positions depend on real records, so they are used for evaluation only and are never written
to the synthetic dataset.

## Feedback loop

**Harmonisation parameters.** The vector of Equation 12 holds one sampling weight per ward. The signal is the
mean of three ward-level deviations (true positive rate, macro F1, closeness to the real features), scaled by the
remaining budget. The step falls from 1.0 to 0.1 on a cosine curve.

**Convergence.** Equation 13 uses the largest absolute change over macro F1, sEOD, ZPR and sFID, where sFID is
mapped to 1 / (1 + sFID) so that all four share one scale. The privacy budget only ever grows, so it stops the
loop through its limit and not through this test.

## Validation

**sFID** is the Fréchet distance in the PCA space, with equal class weights on both sides. For a single source,
the other layers are held at their mean.

**Variogram Fidelity and Moran's I Preservation** compare the risk map predicted by the classifier with the
observed risk map. Fidelity is one minus the relative area between the two variograms. Preservation is one minus
the relative error of Moran's I.

**Membership attack.** Four shadow models repeat the training on random halves of the training pixels. A logistic
regression learns membership from the class confidences. The target is the classifier trained on synthetic data,
so the same attack applies to every generator. Under blocked validation the non-members are validation pixels from
the training wards, because test wards differ in location and an attacker could mistake that for membership.

**Post-hoc condition A5.** The Laplace scale is the interquartile range of each feature divided by epsilon. It is
an approximation and carries no formal guarantee.

## Explanation

**Spatial units** are the 50 m cells of the k-anonymity step.

**GWFA.** The local coefficients come from a ridge regression of the class probabilities within an adaptive
Gaussian kernel, at 2,000 training locations. They are converted to the original layers with the PCA loadings.

**CSD.** A Random Forest has no gradient. The search starts at the nearest real pixels of the target class, moves
to the decision boundary by bisection and removes changes that are not needed. The result is an upper bound of
the minimum in Equation 15.

**Adversarial attacks.** FGSM and PGD need gradients too. They are built on a neural network trained to reproduce
the forest, and their success is measured on the forest. Epsilon is relative to the range of each feature.

## Baseline generators

CTGAN uses the reference implementation with its default settings. DP-CTGAN combines the CTGAN generator and data
encoding with a DP-SGD discriminator. TabDDPM uses its Gaussian part only, because all features are numerical and
the class is the condition. Its predicted clean sample is kept inside the training range during sampling, which
stops the reverse process from diverging.
