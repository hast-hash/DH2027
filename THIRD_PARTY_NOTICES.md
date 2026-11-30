# 第三者のコード

## scripts/porter_stem.py
NLTK(Natural Language Toolkit)3.10.4 の nltk/stem/porter.py を元にしている。
変更点:nltk 内部への依存(StemmerI、demo 関数)を外しただけ。

Copyright (C) 2001-2026 NLTK Project
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
A copy of the License is included in LICENSES/Apache-2.0.txt and is available at https://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.

## scripts/combine_kublapl.py の STOP_WORDS
scikit-learn の ENGLISH_STOP_WORDS(318語)と同じ語の一覧を同梱している。
scikit-learn は BSD 3-Clause License(Copyright (c) the scikit-learn developers)。語の一覧の元は Glasgow Information Retrieval Group の停止語。

## Chart.js(visualize_influence.py と drama_quadrant.py が出力する HTML から読み込む。リポジトリには含めない)
Chart.js 4.4.1、MIT License、https://www.chartjs.org/
