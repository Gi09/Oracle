"""
Módulo de repositório para o OCI AI Gen.
"""
from oci.generative_ai_inference import GenerativeAiInferenceClient
from oci.generative_ai_inference.models import TextContent, Message, GenericChatRequest, BaseChatRequest, ChatDetails, OnDemandServingMode, CohereChatRequest, CohereSystemMessage, CohereUserMessage, ToolDefinition
from oci.exceptions import ServiceError
from oci.generative_ai_inference.models import FunctionDefinition, CohereTool, CohereParameterDefinition
from fastapi import HTTPException
#from log import Logger

#logger = Logger()


class OciAiGenRepository:
    """
    Repository para interagir com a API do OCI AI Gen.
    """
    def __init__(self, client: GenerativeAiInferenceClient):
        """
        Exemplo de inicialização de cliente OCI:
        import oci
        config = oci.config.from_file('~/.oci/config', "DEFAULT")
        endpoint = "https://inference.generativeai.{your-region-here}.oci.oraclecloud.com"
        client = oci.generative_ai_inference.GenerativeAiInferenceClient(config=config, service_endpoint=endpoint)

        Para VM na oci com Instance Principal: <https://docs.cloud.oracle.com/Content/Identity/Tasks/callingservicesfrominstances.htm>
        signer = oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
        client = oci.generative_ai_inference.GenerativeAiInferenceClient(config={}, service_endpoint=endpoint, signer=signer)

        """
        self.client = client
        #logger.info("OciAiGenRepository inicializado.")

    # ------------------------------------------------------
    # Conversão de mensagens estilo OpenAI → OCI
    # ------------------------------------------------------
    def _convert_messages(self, model: str, messages: list):
        """
        Converte mensagens no formato OpenAI:
        [
            {"role": "system", "content": "..."},
            {"role": "user",   "content": "..."},
            {"role": "assistant", "content": "..."}
        ]
        para o formato OCI:
        [
            Message(role="user", content=[TextMessage(text="...")])
        ]
        """
        oci_messages = []
        provider = model.split(".")[0] 
        for msg in messages:
            role = msg["role"]

            if provider in ["cohere"]:
                role_map = {
                    "system": "SYSTEM",
                    "user": "USER",
                    "assistant": "CHATBOT",
                    "chatbot": "CHATBOT"
                }
                oci_role = role_map.get(role, "USER")
                content = TextContent()
                content.text = msg["content"]
                if oci_role == "CHATBOT" or oci_role == "SYSTEM":
                    message = CohereSystemMessage(
                        role=oci_role,
                        message=msg["content"]
                    )
                else:
                    message = CohereUserMessage(
                        role=oci_role,
                        message=msg["content"]
                    )
            else:
                role_map = {
                    "system": "SYSTEM",
                    "user": "USER",
                    "assistant": "ASSISTANT"
                }
                oci_role = role_map.get(role, "USER")
                content = TextContent()
                content.text = msg["content"]
                message = Message()
                message.role = oci_role
                message.content = [content]

            oci_messages.append(message)

        return oci_messages
    
    # ------------------------------------------------------
    # Conversor de tools padrão OpenAI to OCI
    # ------------------------------------------------------
    

    def _convert_tools(self, tools: list, provider: str):
        """
        Converte tools no formato OpenAI-like para os tipos adequados do OCI.
        Se 'cohere', usa CohereTool; caso contrário, FunctionDefinition.
        OpenAI-like: {'name':..., 'description':..., 'parameters': {...}}
        """
        converted_tools = []
        for tool in tools:
            try:
                name = tool.get('name')
                desc = tool.get('description')
                params = tool.get('parameters')
                if not all([name, desc, params]):
                    raise ValueError(f"Tool [{tool}] deve conter 'name', 'description' e 'parameters'")
                
                if provider == "cohere":
                    cohere_tool = CohereTool()
                    cohere_tool.name = name
                    cohere_tool.description = desc

                    properties = params.get("properties", {})
                    required_fields = params.get("required", [])

                    param_defs = {}

                    for p_name, p_info in properties.items():
                        param_defs[p_name] = CohereParameterDefinition(
                            type=p_info.get("type", "string"),
                            description=p_info.get("description", ""),
                            is_required=p_name in required_fields
                        )

                    cohere_tool.parameter_definitions = param_defs
                    converted_tools.append(cohere_tool)
                else:
                    func = FunctionDefinition()
                    func.name = name
                    func.description = desc
                    func.parameters = params
                    converted_tools.append(func)
            except Exception as e:
                raise ValueError(f"Erro ao converter tool ({tool.get('name', '<sem nome>')}): {str(e)}")
        return converted_tools


    # ------------------------------------------------------
    # Método principal do LLM Gateway
    # ------------------------------------------------------
    async def chat_completion(self, model: str, messages: list, **kwargs):
        """
        Gera resposta usando o chat do OCI Generative AI.

        Parâmetros aceitos (compatíveis com OpenAI):
        - max_tokens
        - temperature
        - top_p
        - presence_penalty
        - frequency_penalty
        - stop
        """
        
        #logger.info(f"Chamando OCI Generative AI - modelo: {model}")
        try:
            oci_messages = self._convert_messages(model=model, messages=messages)
            provider = model.split(".")[0]
            tools = None
            if kwargs.get("tools"):
                tools = self._convert_tools(kwargs["tools"], provider)

            if provider in ["cohere"]:
                chat_request = CohereChatRequest(
                    chat_history=oci_messages[:-1],
                    message=oci_messages[-1].message,
                    max_tokens=kwargs.get("max_tokens", 512),
                    temperature=kwargs.get("temperature", 0.2),
                    frequency_penalty=kwargs.get("frequency_penalty", 0),
                    presence_penalty=kwargs.get("presence_penalty", 0),
                    top_p=kwargs.get("top_p", 0.95),
                    safety_mode = "CONTEXTUAL",
                    api_format=BaseChatRequest.API_FORMAT_COHERE,
                    tools=tools
                )
            elif provider in ["xai"]:
                chat_request = GenericChatRequest(
                    api_format=BaseChatRequest.API_FORMAT_GENERIC,
                    messages=oci_messages,
                    max_tokens=kwargs.get("max_tokens", 512),
                    temperature=kwargs.get("temperature", 0.2),
                    top_p=kwargs.get("top_p", 0.95),
                    stop=kwargs.get("stop"),
                    tools=tools
                )
            else:
                chat_request = GenericChatRequest(
                    api_format=BaseChatRequest.API_FORMAT_GENERIC,
                    messages=oci_messages,
                    max_tokens=kwargs.get("max_tokens", 512),
                    temperature=kwargs.get("temperature", 0.2),
                    frequency_penalty=kwargs.get("frequency_penalty", 0.0),
                    presence_penalty=kwargs.get("presence_penalty", 0.0),
                    top_p=kwargs.get("top_p", 0.95),
                    stop=kwargs.get("stop"),
                    tools=tools
                )

            chat_detail =ChatDetails(
                serving_mode= OnDemandServingMode(model_id=model),
                chat_request=chat_request,
                compartment_id=kwargs.get("compartment_id")
            )
            chat_response = self.client.chat(chat_detail)
            if provider == "cohere":
                choices = chat_response.data.chat_response
                # print(choices) # Debug Cohere
                formatted_tool_calls = []
                if choices.tool_calls:
                    finish_reason = "tool_calls" 
                    for idx, tc in enumerate(choices.tool_calls):
                        tc_name = getattr(tc, "name", f"tool_{idx}")
                        tc_args = getattr(tc, "parameters", {}) or getattr(tc, "arguments", {})
                        if isinstance(tc_args, str):
                            try:
                                import json
                                tc_args = json.loads(tc_args)
                            except:
                                tc_args = {}
                        formatted_tool_calls.append({
                            "id": f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": tc_name,
                                "arguments": tc_args if isinstance(tc_args, dict) else {}
                            }
                        })
                else:
                    finish_reason = choices.finish_reason
                return { 
                    "id": "oci-" + model,
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": choices.chat_history[-1].role,
                                "content": choices.chat_history[-1].message,
                                "tool_calls": formatted_tool_calls if formatted_tool_calls else None
                            },
                            "finish_reason": finish_reason
                        }
                    ]
                }
            
            choices = chat_response.data.chat_response.choices
            

            if choices:
                choice = choices[0]
                msg = choice.message

                tool_calls = None

                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    tool_calls = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments
                            }
                        }
                        for tc in msg.tool_calls
                    ]

                return {
                    "id": "oci-" + model,
                    "object": "chat.completion",
                    "model": model,
                    "choices": [
                        {
                            "index": choice.index,
                            "message": {
                                "role": msg.role,
                                "content": None if tool_calls else (
                                    msg.content[0].text if msg.content else None
                                ),
                                "tool_calls": tool_calls
                            },
                            "finish_reason": choice.finish_reason
                        }
                    ]
                }
            else:
                #logger.info("Erro ao gerar resposta: nenhuma escolha retornada.")
                return "Nenhuma resposta foi gerada pelo modelo."


        except ServiceError as e:
            #logger.error(f"Erro de serviço do OCI: {e}", exc_info=True)
            raise HTTPException(status_code=e.status, detail=e.message)

        except Exception as e:
            #logger.error(f"Erro inesperado no repositório OCI: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="Erro interno inesperado.")
        

if __name__ == "__main__":
    from oci.config import from_file
    from oci.generative_ai_inference import GenerativeAiInferenceClient
    import asyncio

    # Exemplo de uso do repositório OCI AI Gen
    config = from_file('~/.oci/config', "CHICAGOV2")
    endpoint = "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"
    client = GenerativeAiInferenceClient(config=config, service_endpoint=endpoint)

    repository = OciAiGenRepository(client)
    
    #################################
    ## Teste de todos os modelos
    #################################

    ALL_MODELS = [
        # Cohere (chat)
        "cohere.command-a-03-2025",
        #"cohere.command-latest",
        #"cohere.command-plus-latest",
        #"cohere.command-r-08-2024",
        #"cohere.command-r-plus-08-2024",
        
        # Google Gemini
        #"google.gemini-2.5-pro",
        #"google.gemini-2.5-flash",
        "google.gemini-2.5-flash-lite",

        # Meta Llama
        #"meta.llama-3.1-405b-instruct",
        #"meta.llama-3.2-90b-vision-instruct",
        #"meta.llama-3.3-70b-instruct",
        #"meta.llama-4-maverick-17b-128e-instruct-fp8",
        "meta.llama-4-scout-17b-16e-instruct",

        # OpenAI OSS
        #"openai.gpt-oss-120b",
        "openai.gpt-oss-20b",

        # xAI Grok
        #"xai.grok-code-fast-1",
        "xai.grok-4-fast-non-reasoning",
        #"xai.grok-4-fast-reasoning",
        #"xai.grok-4",
        #"xai.grok-3",
        "xai.grok-3-mini",
        #"xai.grok-3-mini-fast",
        #"xai.grok-3-fast"
    ]

    # async def test_all_models(repository):
    #     messages = [
    #         {"role": "assistant", "content": "Você é um assistente de tradução. Traduza tudo para PT-BR."},
    #         {"role": "user", "content": "Hello, how are you?"}
    #     ]

    #     for model in ALL_MODELS:
    #         print(f"\n=== Testando modelo: {model} ===")

    #         try:
    #             response = await repository.chat_completion(
    #                 model=model,
    #                 messages=messages,
    #                 compartment_id="ocid1.compartment.oc1..aaaaaaaaev2ipyek53f7sck5ibvtnqrp5w2k54qiuk2cikbfati5bk54yhka",
    #                 max_tokens=512,
    #                 temperature=0.5
    #             )

    #             print("Resultado:", response)

    #         except Exception as e:
    #             print(f" Erro ao testar modelo {model}: {e}")

    #     print("\n✔ Teste finalizado para todos os modelos.")
    # asyncio.run(test_all_models(repository))

    #################################
    ## Teste de tools
    #################################
    model = "cohere.command-a-03-2025" # Ajuste para o modelo de sua preferência

    openai_tools = [
        {
            "name": "get_weather",
            "description": "Obter previsão do tempo para uma cidade.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Nome da cidade"
                    }
                },
                "required": ["city"]
            }
        },
        {
            "name": "echo_tool",
            "description": "Retorna o argumento recebido.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Texto para echo"
                    }
                },
                "required": ["text"]
            }
        }
    ]
    # Prompt para acionar a tool:
    messages = [
        {"role": "system", "content": "Você pode usar ferramentas para responder."},
        {"role": "user", "content": "Qual o tempo em SP?"}
    ]

    async def test_tools_example(repository):
        print(f"Testando tools no modelo {model}")
        result = await repository.chat_completion(
            model=model,
            messages=messages,
            tools=openai_tools,  
            max_tokens=500,
            temperature=0.5,
            compartment_id="ocid1.compartment.oc1..aaaaaaaaev2ipyek53f7sck5ibvtnqrp5w2k54qiuk2cikbfati5bk54yhka"
        )
        print("Result:", result)
        finish_reason = result['choices'][0]['finish_reason']
        print("Finish reason:", finish_reason)

    asyncio.run(test_tools_example(repository))
