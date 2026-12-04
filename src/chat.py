
from search import search_prompt


def main():
    chain = search_prompt()

    if not chain:
        print(
            "Não foi possível iniciar o chat. "
            "Verifique os erros de inicialização."
        )
        return

    print("\nChat iniciado! Digite 'sair' para encerrar.\n")

    while True:
        question = input("Pergunta: ").strip()

        if question.lower() == "sair":
            print("Chat encerrado.")
            break

        if not question:
            continue

        try:
            response = chain.invoke(question)
            print(f"\nResposta: {response}\n")

        except Exception as error:
            print(
                f"\nErro ao consultar o documento: {error}\n"
            )


if __name__ == "__main__":
    main()
