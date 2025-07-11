from agent.app import TranslationApp
import yaml

app = TranslationApp()

with open('data/en.yml', 'r') as file:
    english_locale_data = yaml.safe_load(file).get('en')

output_languages = {
    'ta': 'Tamil',
    # 'hi-IN': 'Hindi'
}
output_locale_datas = {}
for code, language in output_languages.items():
    output_locale_datas[code] = {}
    for key, text in english_locale_data.items():
        translated_text = app.invoke(text, language)
        output_locale_datas[code][key] = translated_text

print(output_locale_datas)
with open('data/other.yml', 'w') as file:
    yaml.dump(output_locale_datas, file, allow_unicode=True, width=float('inf'))