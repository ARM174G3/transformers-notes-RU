import gc
import time
import warnings

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DynamicCache,
    TextStreamer,
)

# фильтруем предупреждение от bitsandbytes об автоматическом приведении типов
# чтобы не засорять вывод
warnings.filterwarnings("ignore", message=".*MatMul8bitLt: inputs will be cast.*")

MODEL_CHECKPOINT = "google/gemma-3-4b-it"

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_CHECKPOINT,
    device_map="cuda:0",
    dtype=torch.bfloat16,
    quantization_config=quantization_config,
)
model_cache = DynamicCache(config=model.config)
streamer = TextStreamer(tokenizer=tokenizer, skip_prompt=True, skip_special_tokens=True)

chat_history = [{"role": "system", "content": "Относись ко всему скептично."}]

# принимаем пользовательский ввод
print("> user: ", end="")
user_input = input()
while user_input != "exit()":
    # обновляем историю чата пользовательским вводом и преобразуем её во входные данные модели
    chat_history.append({"role": "user", "content": user_input})
    chat_history_formatted = tokenizer.apply_chat_template(
        chat_history, add_generation_prompt=True, tokenize=False
    )
    model_input = tokenizer(
        chat_history_formatted, add_special_tokens=False, return_tensors="pt"
    ).to(model.device)

    # генерируем вывод модели и измеряем время генерации
    print("> model: ", end="")

    start = time.perf_counter()
    model_output = model.generate(
        **model_input,
        max_new_tokens=3000,
        # применяем сэмплирование
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        top_k=40,
        # переиспользуем кэш
        use_cache=True,
        past_key_values=model_cache,
        # генерируем вывод в режиме стриминга
        streamer=streamer,
    )
    end = time.perf_counter()
    # перемещаем каретку вывода на строку выше чтобы невилировать переход на новую строку устанавливаемый всегда перед <end_of_turn> токеном
    print("\033[A", end="", flush=True)

    # выводим число сгенерированных токенов и скорость генерации
    model_generated_length = model_output[0][model_input.input_ids.shape[1] :].shape[0]
    print(
        f"<{model_generated_length} tokens; {model_generated_length / (end - start):.1f} tps>"
    )

    # извлекаем текст сгенерированный моделью без учёта спец. токенов и обновляем историю чата
    model_output_text = tokenizer.decode(
        model_output[0][model_input.input_ids.shape[1] :], skip_special_tokens=True
    )
    chat_history.append({"role": "assistant", "content": model_output_text})

    # принимаем пользовательский ввод
    print("> user: ", end="")
    user_input = input()

# удаляем ссылки модель с токенизатором
del tokenizer
del model

# подождём когда все операции на GPU завершатся и произведём очистку кэша
torch.cuda.synchronize()
gc.collect()  # собираем мусор
torch.cuda.empty_cache()  # чистим кэш
