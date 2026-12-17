# Dataset

`Fraud_Detection_Dataset.csv.gz` (gzip-compressed CSV, about 63 MB; 175 MB uncompressed) contains 1,000,000 synthetic card transactions with 17 columns. It is the `fraud_detection_dataset` table loaded into the Bronze layer of the lakehouse and profiled in the LakeRoute benchmark (100,000 rows).

| Column | Type | Description |
|---|---|---|
| `transaction_id` | string | transaction identifier |
| `timestamp` | timestamp (ISO 8601, UTC) | transaction time |
| `customer_id` | string | customer identifier |
| `card_id` | string | card identifier |
| `device_id` | string | device identifier |
| `ip_address` | string | IP address of the request |
| `merchant_id` | string | merchant identifier |
| `merchant_category` | string | merchant category (11 values) |
| `merchant_country` | string | merchant country code |
| `merchant_city` | string | merchant city |
| `merchant_latitude` | double | merchant latitude |
| `merchant_longitude` | double | merchant longitude |
| `transaction_type` | string | transaction type |
| `amount` | double | transaction amount |
| `currency` | string | currency |
| `is_fraud` | integer (0/1) | fraud label (target), about 0.15% positive |
| `fraud_type` | string | fraud type, empty for legitimate transactions |

pandas reads the compressed file directly:

```python
import pandas as pd
df = pd.read_csv("data/Fraud_Detection_Dataset.csv.gz")
```

Source and license: [TO BE COMPLETED BY THE AUTHORS]
