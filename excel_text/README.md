# Excel → テキスト変換ファイル

## 方法A：完全復元（書式・結合セル・色・数式すべてそのまま）
`base64/*.b64.txt` の中身を全部コピーし、社用PCでテキストファイルとして保存（例: `Approach1_PairMLP.b64.txt`）。
その後、以下のどちらかで .xlsx に戻す。

**コマンドプロンプト（certutil）**
```
certutil -decode Approach1_PairMLP.b64.txt Approach1_PairMLP.xlsx
```

**PowerShell**
```
[IO.File]::WriteAllBytes("$PWD\Approach1_PairMLP.xlsx", [Convert]::FromBase64String((Get-Content .\Approach1_PairMLP.b64.txt -Raw)))
```

## 方法B：コピペで再作成（中身と数式のみ、書式は失われる）
各フォルダの `NN_シート名.tsv` が1シートに対応（タブ区切り）。
1. GitHub上でファイルを開き「Raw」を表示 → 全選択してコピー
2. Excel で新しいシートを作り、シート名を同じにする
3. A1 セルを選択して貼り付け（数式 `=COUNTIF(...)` などはそのまま数式として入る）
※ 結合セル・色・列幅・グラフ/図形は再現されない
