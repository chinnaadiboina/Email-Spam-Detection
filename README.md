# Email Spam Detection

Paste sample English text and choose Classify email. Try 'Claim free cash now' and 'Tomorrow morning team meeting'. NLTK tokenizes and stems words without extra downloads. A TF-IDF transformer and logistic regression classifier train on the included 40 synthetic examples. Unrecognized text returns Unknown.

For practice, add rows to emails.csv with label spam or ham (legitimate) and a text field. Quote text containing commas. Restart the server after edits. Tests are smoke checks only. Evaluate on independent labeled data before drawing accuracy conclusions. Never rely on this demo to decide if an email is safe.

## Run in Windows Command Prompt

Install Python 3.11 and open Command Prompt in the extracted folder containing app.py.

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python test_app.py
python -m streamlit run app.py
```

The test exits silently on success. Use Ctrl+C in the terminal to stop the process.
