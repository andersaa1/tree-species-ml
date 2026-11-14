# Intermediate presentation, speech (~5 min)

## Slide 1, title (~15 s)

Hi, we are the tree species team. Our project is about recognising tree species in Estonian forests from satellite images. Our partner is Liis Lille, who worked on this task in her master's thesis, and we build on her data and her results.

## Slide 2, team (~20 s)

Ander works on data loading and the split, model training and CI/CD. Juhan does the modelling: he trains and evaluates the pixel CNN. Kaaren works on data preprocessing and trained the stand CNN. And Ruslan is the project manager: he downloaded the satellite data and is responsible for the report and presentations.

## Slide 3, data (~50 s)

The task: predict the dominant tree species of each forest stand.

Why it matters: today species are recorded in forest inventory fieldwork, which is slow and expensive. A model can't replace it, but it can help the forestry agency keep their data up to date.

Input: Sentinel-2 images of 2025, five tiles of 25 by 25 km, 26 cloud-free dates, 14 values per pixel and date. So each pixel is a time series through the year.

Labels: the Forest Register, 9,117 stands. We take only pixels at least 20 m inside a stand, which gives 437 thousand labelled pixels.

The key problem is imbalance: birch and pine are 75% of pixels, aspen and black alder only 2 to 3%.

## Slide 4, pipeline (~45 s)

Here is the pipeline. We downloaded the tiles from the Copernicus Data Space with the partner's script, about 16 gigabytes. Then we cut out the stand pixels and split the data on a 5 by 5 kilometre grid, the same split as in the thesis. So neighbouring pixels never end up in both train and test, and our numbers are comparable with hers. We train on the university HPC cluster and evaluate with the thesis metrics: accuracy, macro-F1, kappa and the confusion matrix.

We tried two kinds of input: stand averages, where one sample is one stand, and pixel time series, where one sample is one pixel.

## Slide 5, results (~60 s)

First results, all on the thesis test set. Blue is accuracy, orange is macro-F1, which weighs all species equally, so it is lower because of the rare classes.

Our CNN on stand data, based on seasonal pseudo-images from a 2025 paper, reaches 0.83 accuracy and 0.63 macro-F1. That is on the level of the thesis Random Forest, still below XGBoost at 0.87. But XGBoost also uses canopy height and soil, and our CNN so far uses only Sentinel-2.

If we keep only predictions where the model is at least 80% sure, accuracy goes up to 95%, and that still covers almost three quarters of the stands.

The pixel CNN gets 0.79, but it is scored per pixel, so it is not directly comparable yet.

## Slide 6, errors (~45 s)

This is the confusion matrix of the pixel CNN on the test set: rows are the true species, columns the prediction. Pine and birch are mostly right, over 80%. The errors make sense: 24% of black alder is predicted as grey alder, and 13% of spruce as pine. Similar species look similar from space too. Aspen is predicted about twice as often as it really occurs, so the class weights pushed it too far. And the other class has only one stand in the test set, so we cannot really judge it.

## Slide 7, problems and next steps (~50 s)

The main problem is overfitting: the pixel CNN gets 0.95 on train and 0.79 on test. Validation and test also differ, 0.89 versus 0.79, because the spatial split gives them a different species mix. The test set is 17% of pixels, a bit below the 20% we aim for, and the rare classes have few stands.

Next steps: regularisation, like dropout, augmentation and fewer pixels from the same stand. Voting pixel predictions per stand, to compare fairly with the thesis. Downloading tiles with more rare species, since we still have quota. And adding the height and soil features that XGBoost uses.

Thank you, we are happy to take questions.
