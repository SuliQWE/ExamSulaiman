import streamlit as st
import requests
from PIL import Image
import io

api_url = 'http://127.0.0.1:8000/predict/'

st.title('Exam Project')

uploaded_file = st.file_uploader('Вставьте картинку:', type=['png','jpg','jpeg'])
if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    st.image(image, caption='Загруженное изображение', width=150)

    if st.button('Отправить'):
        try:

            uploaded_file.seek(0)
            files = {'file': (uploaded_file.name, uploaded_file, uploaded_file.type)}
            response = requests.post(api_url, files=files)

            if response.status_code == 200:
                result = response.json()
                st.success('Ответ получен')
                st.write(f'Я думаю это : {result["Answer"]}')
                st.write(f'Я уверен на : {result["confidence"]}%')
            else:
                    st.error(f'Ошибка: {response.status_code}')
        except requests.exceptions.RequestException:
                st.error(f'Нет подключения')