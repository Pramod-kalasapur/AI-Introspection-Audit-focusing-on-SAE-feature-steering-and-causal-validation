# Read the file
with open('create_dataset.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace curly quotes with straight quotes
# U+201C = left double quotation mark, U+201D = right double quotation mark
# U+2018 = left single quotation mark, U+2019 = right single quotation mark
content = content.replace(chr(0x201c), '"')
content = content.replace(chr(0x201d), '"')
content = content.replace(chr(0x2018), "'")
content = content.replace(chr(0x2019), "'")

# Write back
with open('create_dataset.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Fixed fancy quotes')
