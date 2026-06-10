import cv2

# Загружаем классификаторы
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Читаем изображение из папки
image_path = 'driver.jpg' # Убедись, что файл с таким именем лежит в папке
img = cv2.imread(image_path)

if img is None:
    print("Ошибка: Не удалось загрузить изображение. Проверь имя файла!")
else:
    # Конвертируем в серый цвет
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Ищем лицо
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    eyes_detected = False

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]
        
        # Ищем глаза внутри лица
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10, minSize=(15, 15))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            eyes_detected = True

    # Проверка статуса для фото
    if len(faces) > 0 and not eyes_detected:
        cv2.putText(img, "STATUS: Sleepy Driver!", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    elif len(faces) == 0:
        cv2.putText(img, "STATUS: No Driver Detected!", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
    else:
        cv2.putText(img, "STATUS: Active & Safe", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Показываем результат
    cv2.imshow('Photo Driver Test', img)
    cv2.waitKey(0) # Окно будет открыто, пока ты не нажмешь любую клавишу
    cv2.destroyAllWindows()