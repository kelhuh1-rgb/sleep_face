import cv2

# Загружаем каскады Хаара для лица и глаз
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Запускаем веб-камеру (0 - встроенная камера)
cap = cv2.VideoCapture(0)

while True:
    # Считываем текущий кадр с камеры
    ret, frame = cap.read()
    if not ret:
        break

    # Зеркально отражаем кадр (чтобы водителю было привычнее смотреть)
    frame = cv2.flip(frame, 1)
    
    # Конвертируем в серый цвет для ускорения работы алгоритма
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Ищем лица на кадре
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
    
    # Флаг, который показывает, открыты ли глаза
    eyes_detected = False

    for (x, y, w, h) in faces:
        # Рисуем синий прямоугольник вокруг лица
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # Область интереса (ROI) — ищем глаза только внутри найденного лица
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        
        # Ищем глаза внутри зоны лица
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))
        
        for (ex, ey, ew, eh) in eyes:
            # Рисуем зеленые прямоугольники вокруг глаз
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
            eyes_detected = True

    # --- ЛОГИКА БЕЗОПАСНОСТИ ---
    if len(faces) > 0 and not eyes_detected:
        # Если лицо есть, но глаза закрыты (не обнаружены) -> Водитель засыпает!
        cv2.putText(frame, "WARNING: WAKE UP!", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)
    elif len(faces) == 0:
        # Если лица вообще нет в кадре -> Водитель отвлекся или упал на руль!
        cv2.putText(frame, "DRIVER DISTRACTED!", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3, cv2.LINE_AA)
    else:
        # Если всё в порядке (лицо есть, глаза открыты)
        cv2.putText(frame, "Status: Safe", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Отображаем результат в окне
    cv2.imshow('Driver Safety System (Anti-Drowsiness)', frame)

    # Выход из программы при нажатии на клавишу 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождаем ресурсы камеры и закрываем окна
cap.release()
cv2.destroyAllWindows()