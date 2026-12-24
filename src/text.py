"""Deterministic local email text cleaning; never render HTML or follow links."""
import html,re,unicodedata
import pandas as pd
# Source messages are already tokenized in places; allow whitespace within URL/address punctuation.
URL=re.compile(r'(?i)\b(?:https?\s*:\s*/\s*/\s*|www\s*\.\s*)\S+(?:\s*[/.:?=&_-]\s*\S+)*')
EMAIL=re.compile(r'(?i)\b[\w.+-]+\s*@\s*[\w-]+(?:\s*\.\s*[\w-]+)+')
PHONE=re.compile(r'(?<!\w)(?:\+?\d[\d\s().-]{6,}\d)(?!\w)')
HEADERS=re.compile(r'(?im)^\s*(?:from|to|cc|bcc|sent|date|received|message-id|return-path|x-[\w-]+)\s*:[^\n]*$')
TAG=re.compile(r'<\s*/?\s*[a-zA-Z][^<>\n]{0,350}>')
NUM=re.compile(r'\d+')
SUBJECT=re.compile(r'(?im)^\s*subject\s*:\s*')
def normalize_text(value):
    if value is None or not isinstance(value,str):return ''
    s=unicodedata.normalize('NFKC',html.unescape(value)).lower()
    s=s.replace('\r\n','\n').replace('\r','\n')
    s=HEADERS.sub(' ',s);s=SUBJECT.sub(' ',s)
    s=TAG.sub(' ',s)
    s=EMAIL.sub(' emailtoken ',s);s=URL.sub(' urltoken ',s)
    s=PHONE.sub(' phonetoken ',s);s=NUM.sub(' numtoken ',s)
    # Preserve punctuation for character n-grams; normalize all whitespace.
    return ' '.join(s.split())
def normalize_many(values):return [normalize_text(v) for v in values]
