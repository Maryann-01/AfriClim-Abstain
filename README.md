# AfriClim-Abstain

A pipeline for transcribing handwritten African weather records with an open vision-language model, using the model's confidence to flag the values that need human checking.
 
The study is still under development, and results will be added when the evaluation is complete.

## Introduction

Millions of pages of historical African weather observations exist only as scanned images. Typing them by hand is slow and expensive, and automatic transcription still makes errors, so its output has to be checked before it can be used for climate research.

This project applies selective prediction to that problem. An open vision-language model transcribes each value on a sheet, uncertainty signals are computed for every value, and only values that pass a threshold are accepted automatically. The threshold is chosen so that the error rate among accepted values stays below a set target. The remaining values go to a person, so manual checking is limited to the values most likely to be wrong.

The method is evaluated on 100 scanned sheets from the weather station of Mananjary, Madagascar (1955–1960), for which typed transcriptions exist to serve as an answer key. Each sheet holds one month of daily observations on one of three printed forms (rain and evaporation; air temperature, humidity and cloud cover; pressure and wind).

## Method

```
 scanned sheet
      │
      ▼
 crop the data table from the page
      │
      ▼
 Qwen3-VL-4B reads the table  ──►  every value, as JSON
      │
      ▼
 uncertainty signals for each value
   • token probability of its digits
   • agreement with other models
   • arithmetic consistency (e.g. evening + morning rain = total)
      │
      ▼
 calibrate, then choose a threshold with a guaranteed error rate
      │
      ▼
 accept automatically   or   send for human review
```

The model is [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), used without fine-tuning. It reads the whole table and returns every value as JSON. The prompt and settings were selected on a development set of 12 sheets and held fixed for the 88-sheet held-out test set.

The model writes one digit per token. With greedy decoding, the probability of each generated token is the maximum softmax probability at that step, and a value's score is its minimum token probability, i.e. the probability of its least certain digit. Agreement with other open models and the sheets' own arithmetic (totals and means) are used as further signals, since they can catch errors the model is confident about. The scores are then calibrated, and the acceptance threshold is chosen with Learn-then-Test, which bounds the error rate among accepted values.

Readings are scored against typed transcriptions, after correcting typist slips found with the sheets' arithmetic.

## Results

To be added.

## TODO

- [x] Build the answer key and correct typist slips
- [x] Select the prompt and settings on the development set
- [x] Read the 88 test sheets and record token probabilities
- [ ] Score the readings and calibrate the confidence scores
- [ ] Read the test sheets with other open models
- [ ] Choose the acceptance threshold with Learn-then-Test

## Data

The sheets come from the ACMAD collection of African weather records. The scans and the typed transcriptions used as the answer key were provided by ICARUS (Maynooth University) through its Climate Data Rescue-Africa project.

The data are not included in this repository and must not be redistributed. Model readings and results files are also kept private. To request access, contact ICARUS.

## Environment

- Kaggle notebooks with GPU T4 x2 and Internet on (to download the model and the data). The code uses Kaggle secrets and Kaggle's folder layout.
- Python libraries are installed in each notebook's first cell, with `transformers==5.19.0` pinned.
- Reading the 88 test sheets takes about 19 GPU-hours on 2×T4.

## How to run

1. Import the notebooks into Kaggle. They are numbered in the order they run.
2. With data access, add the data link as a Kaggle secret named `DROPBOX_URL` (Add-ons → Secrets → Add secret, then switch it on for the notebook). Never put the link itself in code or on GitHub.
3. Run long notebooks with Save Version → Save & Run All, so they keep running when the browser is closed.
