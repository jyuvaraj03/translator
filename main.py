from agent.app import TranslationApp

app = TranslationApp()


def main():
    translation_inputs = [
        ("Present", "Tamil", "'Present' as in 'gifting'"),
        ("Bank", "Tamil"),
        ("Hello", "Tamil"),
        ("The pen is empty.", "Tamil", "Referring to an animal enclosure"),
        ("The pen is empty.", "Tamil"),
        ("Look at my fly.", "Tamil"),
        ("I work at ACME corp", "Tamil"),
    ]
    for translation_input in translation_inputs:
        print(app.invoke(*translation_input))


if __name__ == "__main__":
    main()
