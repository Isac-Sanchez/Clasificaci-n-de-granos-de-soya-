import tensorflow as tf  # Importa TensorFlow con el alias tf. Se usa para cargar el SavedModel, crear tensores y ejecutar la inferencia.
import numpy as np  # Importa NumPy como np (operaciones numéricas, arrays).
from PIL import Image  # Importa la clase Image de Pillow para operaciones de imagen (redimensionar con buena calidad).
import cv2  # Para capturar y mostrar video de la webcam o cargar imágenes de archivo
import os  # Para verificar rutas
#Intenta importar tkinter para ablir un explorador de archivos
try:
    from tkinter import filedialog, Tk  # Para abrir explorador de archivos
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False
    print("tkinter no disponible. Usando entrada manual de ruta.")

# Ruta corregida: desde CODIGO, apunta a la subcarpeta del modelo
modelo_ruta = 'converted_savedmodel/model.savedmodel'
if not os.path.exists(modelo_ruta):
    print(f"Error: No se encuentra la ruta del modelo: {modelo_ruta}")
    print("Verifica la estructura de carpetas.")
    exit()

# Carga el modelo SavedModel
try:
    modelo = tf.saved_model.load(modelo_ruta)
    inferencia = modelo.signatures['serving_default']  # Firma por defecto de Teachable Machine
    print("¡Modelo cargado exitosamente!")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    exit()

# Carga las clases desde labels.txt (en converted_savedmodel)
labels_ruta = 'converted_savedmodel/labels.txt'
if os.path.exists(labels_ruta):
    with open(labels_ruta, 'r') as f:
        clases = [line.strip() for line in f.readlines()]
    print(f"Clases cargadas: {clases}")
else:
    print("No se encontró labels.txt. Usando clases de ejemplo.")
    clases = ['Clase 1', 'Clase 2']  # Cambia por tus clases manualmente si no hay archivo

# Función para preprocesar frame/imagen (redimensiona a 224x224, normaliza a float32)
def preprocesar_frame(frame):
    # Convierte BGR (OpenCV) a RGB (para PIL)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Redimensiona y convierte a array
    img_pil = Image.fromarray(frame_rgb).resize((224, 224))
    img_array = np.array(img_pil, dtype=np.float32) / 255.0  # float32 explícito
    img_array = np.expand_dims(img_array, axis=0)  # Batch de 1
    return img_array

# Función para analizar una imagen (común para webcam o archivo)
def analizar_imagen(imagen):
    clase_pred = "Desconocida"
    confianza = 0.0
    try:
        # Preprocesa la imagen
        entrada = preprocesar_frame(imagen)
        
        # Predicción con input nombrado y dtype correcto
        prediccion = inferencia(sequential_9_input=tf.constant(entrada, dtype=tf.float32))
        salidas = prediccion['sequential_11'][0].numpy()  # Usa 'sequential_11' en lugar de 'predictions'
        
        # Encuentra la clase con mayor probabilidad
        indice_clase = np.argmax(salidas)
        clase_pred = clases[indice_clase]
        confianza = salidas[indice_clase] * 100
        
        # Debug: Imprime en terminal
        print(f"Predicción: {clase_pred} ({confianza:.1f}%) - Probs: {salidas}")
        
    except Exception as e:
        # Si falla, muestra error
        print(f"Error en predicción: {e}")
    
    # Dibuja el resultado en la imagen
    if confianza > 0:
        cv2.putText(imagen, f'{clase_pred}: {confianza:.1f}%', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)  # Verde
    else:
        cv2.putText(imagen, 'Error en análisis', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)  # Rojo
    
    return imagen

print("¡Bienvenido al analizador de estados de soja!")
print("Elige una opción:")
print("1. Webcam (presiona ESPACIO para tomar foto)")
print("2. Archivo de imagen (se abrirá el explorador si está disponible, o pide ruta manual)")

opcion = input("Ingresa 1 o 2: ").strip()

while True:
    if opcion == "1":
        # Opción webcam: Preview hasta que tomes foto
        cap = cv2.VideoCapture(0)  # Webcam por defecto
        if not cap.isOpened():
            print("Error: No se pudo abrir la webcam. Verifica permisos.")
            break
        
        print("Preview en vivo. Presiona ESPACIO para tomar foto, o ESC para salir.")
        preview_mode = True
        while preview_mode:
            ret, frame = cap.read()
            if not ret:
                print("Error: No se pudo leer el frame.")
                break
            
            cv2.imshow('Preview Webcam - Presiona ESPACIO para tomar foto', frame)
            
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord(' '):  # ESPACIO: Toma foto
                foto = frame.copy()
                print("¡Foto tomada!")
                preview_mode = False
            elif tecla == 27:  # ESC: Salir
                print("Saliendo...")
                cap.release()
                cv2.destroyAllWindows()
                exit()
        
        # Analiza la foto
        foto_analizada = analizar_imagen(foto)
        
        # Crea ventana redimensionable para mostrar la imagen completa
        cv2.namedWindow('Análisis de Foto - Presiona cualquier tecla para continuar', cv2.WINDOW_NORMAL)
        cv2.imshow('Análisis de Foto - Presiona cualquier tecla para continuar', foto_analizada)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cap.release()
        
    elif opcion == "2":
        # Opción archivo: Intenta explorador, fallback a ruta manual
        ruta_archivo = ""
        if TKINTER_AVAILABLE:
            print("Abriendo explorador de archivos...")
            try:
                root = Tk()
                root.withdraw()  # Oculta la ventana principal
                root.attributes('-topmost', True)  # Lleva al frente
                root.update()  # Fuerza actualización
                ruta_archivo = filedialog.askopenfilename(
                    title="Selecciona una imagen de soja",
                    filetypes=[("Archivos de imagen", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif")]
                )
                root.destroy()
                print("Explorador cerrado.")
            except Exception as e:
                print(f"Error al abrir explorador: {e}. Usando entrada manual de ruta.")
                TKINTER_AVAILABLE = False  # Desactiva para próximas
        
        if not ruta_archivo and TKINTER_AVAILABLE == False:
            ruta_archivo = input("Ingresa la ruta completa del archivo de imagen (ej. C:/imagen.jpg): ").strip()
        
        if not ruta_archivo:
            print("No se seleccionó ningún archivo.")
            continue
        
        foto = cv2.imread(ruta_archivo)
        if foto is None:
            print("Error: No se pudo cargar la imagen. Verifica el formato (JPG, PNG, etc.).")
            continue
        
        print(f"¡Imagen cargada desde: {ruta_archivo}!")
        
        # Analiza la imagen
        foto_analizada = analizar_imagen(foto)
        
        # Crea ventana redimensionable para mostrar la imagen completa
        cv2.namedWindow('Análisis de Imagen - Presiona cualquier tecla para continuar', cv2.WINDOW_NORMAL)
        cv2.imshow('Análisis de Imagen - Presiona cualquier tecla para continuar', foto_analizada)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    else:
        print("Opción inválida. Elige 1 o 2.")
        continue
    
    # Pregunta si continuar con más análisis
    continuar = input("\n¿Quieres analizar otra? (s/n): ").strip().lower()
    if continuar != 's':
        print("¡Programa terminado!")
        break
    
    # Pregunta de nuevo la opción para el siguiente análisis
    print("\nElige una opción para el siguiente análisis:")
    print("1. Webcam")
    print("2. Archivo de imagen")
    opcion = input("Ingresa 1 o 2: ").strip()