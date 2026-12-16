"""Constants for the UCI Online Retail data: columns, dtypes, codes and the download source.

Shared contract between the data side and the agent side. Change it only in a pull request
both authors approve.
"""

# The 8 columns of the UCI file, in the order the rest of the pipeline expects.
RAW_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

# Read these as text: invoices carry "C" (cancelled) and "A" (bad-debt adjustment) prefixes,
# and stock codes carry letters ("85123A", "POST") and leading zeros.
RAW_READ_DTYPES = {"InvoiceNo": str, "StockCode": str}

# The cleaned DataFrame, in column order. Text columns use pandas' nullable "string" dtype,
# so a missing CustomerID is <NA>. Money stays float64 so sums don't lose cents.
CLEAN_DTYPES = {
    "InvoiceNo": "string",
    "StockCode": "string",
    "Description": "string",
    "Quantity": "int64",
    "InvoiceDate": "datetime64[ns]",
    "UnitPrice": "float64",
    "CustomerID": "string",  # "17850", or <NA>: those rows are real sales and are kept
    "Country": "string",
    "Revenue": "float64",  # Quantity x UnitPrice, rounded to 2 decimals
    "Month": "string",  # "YYYY-MM", so Dec 2010 and Dec 2011 stay apart
}
CLEAN_COLUMNS = list(CLEAN_DTYPES)
# Text columns whose whitespace is stripped and whose blanks count as missing.
TEXT_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Country"]
# The only column allowed to stay missing after cleaning.
NULLABLE_COLUMNS = {"CustomerID"}

# Postage, fees and manual adjustments: not products, so they would distort product tasks.
NON_PRODUCT_CODES = frozenset(
    {"POST", "DOT", "M", "D", "C2", "S", "B", "BANK CHARGES", "AMAZONFEE", "CRUK", "PADS"}
)
NON_PRODUCT_PREFIXES = ("GIFT_",)  # gift vouchers
CANCELLATION_PREFIX = "C"  # invoice numbers that start with "C" are cancellations

# The download: the file inside the UCI zip, the zip's URL, and the zip's known checksum,
# so a changed or corrupted download is caught before it is used.
RAW_FILENAME = "Online Retail.xlsx"
DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DATASET_SHA256 = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"
