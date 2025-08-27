import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications
from tensorflow.keras.applications import MobileNetV2
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import os
import pickle
from collections import defaultdict
import urllib.request
import zipfile

class FaceRecognitionSystem:
    def __init__(self):
        self.face_detector = self._initialize_face_detector()
        self.face_recognizer = None
        self.label_encoder = LabelEncoder()
        self.embeddings = defaultdict(list)
        self.svm_classifier = None
        
    def _initialize_face_detector(self):
        """Inicializar detector de faces usando Haar Cascades como fallback"""
        try:
            # Tentar carregar Haar Cascade (já incluído no OpenCV)
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if os.path.exists(cascade_path):
                return cv2.CascadeClassifier(cascade_path)
            else:
                # Download alternativo se necessário
                return self._download_haar_cascade()
        except:
            return self._download_haar_cascade()
    
    def _download_haar_cascade(self):
        """Fazer download do Haar Cascade se não estiver disponível"""
        print("Fazendo download do Haar Cascade...")
        url = "https://github.com/opencv/opencv/raw/master/data/haarcascades/haarcascade_frontalface_default.xml"
        local_path = "haarcascade_frontalface_default.xml"
        
        urllib.request.urlretrieve(url, local_path)
        return cv2.CascadeClassifier(local_path)
    
    def _build_face_embedding_model(self):
        """Construir modelo para extração de características faciais"""
        base_model = MobileNetV2(
            input_shape=(160, 160, 3),
            include_top=False,
            weights='imagenet',
            pooling='avg'
        )
        
        # Congelar camadas base
        for layer in base_model.layers:
            layer.trainable = False
            
        # Adicionar camadas personalizadas
        x = layers.Dense(512, activation='relu')(base_model.output)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu')(x)
        
        return models.Model(inputs=base_model.input, outputs=x)
    
    def detect_faces(self, image, scale_factor=1.1, min_neighbors=5):
        """Detectar faces em uma imagem usando Haar Cascades"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        
        face_images = []
        boxes = []
        
        for (x, y, w, h) in faces:
            face = image[y:y+h, x:x+w]
            if face.size > 0:
                face_images.append(face)
                boxes.append((x, y, x+w, y+h))
        
        return face_images, boxes
    
    def preprocess_face(self, face_image):
        """Pré-processamento da imagem da face"""
        face = cv2.resize(face_image, (160, 160))
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)  # Converter para RGB
        face = face.astype('float32')
        face = (face - 127.5) / 127.5  # Normalizar para [-1, 1]
        return np.expand_dims(face, axis=0)
    
    def extract_embeddings(self, face_images):
        """Extrair embeddings das faces"""
        if self.face_recognizer is None:
            self.face_recognizer = self._build_face_embedding_model()
        
        embeddings = []
        for face in face_images:
            try:
                processed_face = self.preprocess_face(face)
                embedding = self.face_recognizer.predict(processed_face, verbose=0)
                embeddings.append(embedding[0])
            except Exception as e:
                print(f"Erro ao extrair embedding: {e}")
                continue
        
        return np.array(embeddings) if embeddings else np.array([])
    
    def collect_training_data(self, data_dir):
        """Coletar dados de treinamento de um diretório"""
        print("Coletando dados de treinamento...")
        
        for person_name in os.listdir(data_dir):
            person_dir = os.path.join(data_dir, person_name)
            if os.path.isdir(person_dir):
                print(f"Processando {person_name}...")
                image_count = 0
                
                for img_file in os.listdir(person_dir):
                    if image_count >= 100:  # Limitar por pessoa
                        break
                        
                    img_path = os.path.join(person_dir, img_file)
                    try:
                        image = cv2.imread(img_path)
                        if image is not None:
                            faces, _ = self.detect_faces(image)
                            if faces:
                                embedding = self.extract_embeddings([faces[0]])[0]
                                self.embeddings[person_name].append(embedding)
                                image_count += 1
                                print(f"  ✓ Imagem {image_count}: {img_file}")
                    except Exception as e:
                        print(f"  ✗ Erro em {img_file}: {e}")
        
        print("Coleta de dados concluída!")
    
    def train_classifier(self):
        """Treinar classificador SVM"""
        print("Treinando classificador...")
        
        X = []
        y = []
        
        for label, embeddings_list in self.embeddings.items():
            for embedding in embeddings_list:
                X.append(embedding)
                y.append(label)
        
        if not X:
            raise ValueError("Nenhum dado de treinamento encontrado!")
        
        print(f"Total de amostras: {len(X)}")
        print(f"Pessoas diferentes: {len(set(y))}")
        
        # Codificar labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Treinar SVM
        self.svm_classifier = SVC(kernel='linear', probability=True, C=1.0)
        self.svm_classifier.fit(X, y_encoded)
        
        print("Classificador treinado com sucesso!")
    
    def recognize_faces(self, image, confidence_threshold=0.6):
        """Reconhecer faces em uma imagem"""
        # Detectar faces
        faces, boxes = self.detect_faces(image)
        
        if not faces:
            return [], [], []
        
        # Extrair embeddings
        embeddings = self.extract_embeddings(faces)
        
        if len(embeddings) == 0:
            return [], [], []
        
        # Classificar faces
        try:
            predictions = self.svm_classifier.predict_proba(embeddings)
            recognized_faces = []
            confidences = []
            
            for i, probs in enumerate(predictions):
                max_prob = np.max(probs)
                if max_prob > confidence_threshold:
                    predicted_label = self.label_encoder.inverse_transform([np.argmax(probs)])[0]
                    recognized_faces.append(predicted_label)
                    confidences.append(max_prob)
                else:
                    recognized_faces.append("Desconhecido")
                    confidences.append(max_prob)
            
            return recognized_faces, boxes, confidences
        except:
            return ["Desconhecido"] * len(faces), boxes, [0.0] * len(faces)
    
    def save_model(self, model_path='face_recognition_model.pkl'):
        """Salvar modelo treinado"""
        model_data = {
            'svm_classifier': self.svm_classifier,
            'label_encoder': self.label_encoder,
            'class_names': self.label_encoder.classes_.tolist()
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Modelo salvo em {model_path}")
    
    def load_model(self, model_path='face_recognition_model.pkl'):
        """Carregar modelo treinado"""
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.svm_classifier = model_data['svm_classifier']
            self.label_encoder = LabelEncoder()
            self.label_encoder.classes_ = np.array(model_data['class_names'])
            print("Modelo carregado com sucesso!")
        else:
            print("Modelo não encontrado. É necessário treinar primeiro.")

# Função para visualização
def draw_recognition_results(image, recognized_faces, boxes, confidences):
    """Desenhar resultados do reconhecimento na imagem"""
    result_image = image.copy()
    
    for i, (label, box, confidence) in enumerate(zip(recognized_faces, boxes, confidences)):
        startX, startY, endX, endY = box
        
        # Cor baseada na confiança
        color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255) if confidence > 0.5 else (0, 0, 255)
        
        # Desenhar caixa
        cv2.rectangle(result_image, (startX, startY), (endX, endY), color, 2)
        
        # Texto do label
        text = f"{label}: {confidence:.2f}"
        
        # Fundo para o texto
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(result_image, (startX, startY - text_height - 10), 
                     (startX + text_width, startY), color, -1)
        
        # Texto
        cv2.putText(result_image, text, (startX, startY - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return result_image

# Script de coleta de dados melhorado
def collect_training_data_interactive():
    """Coletar dados de treinamento interativamente"""
    import time
    
    person_name = input("Digite o nome da pessoa: ").strip()
    num_images = int(input("Quantas imagens coletar? (recomendado: 50-100): "))
    
    data_dir = f"data/{person_name}"
    os.makedirs(data_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    count = 0
    
    print(f"\nColetando imagens para {person_name}")
    print("Pressione 'c' para capturar, 'q' para sair")
    print("Posicione-se com boa iluminação e mostre expressões variadas")
    
    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detectar faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml').detectMultiScale(
            gray, 1.3, 5
        )
        
        # Desenhar retângulo ao redor da face
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.putText(frame, f"Imagens: {count}/{num_images}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Coleta de Dados - Pressione C para capturar', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and len(faces) > 0:
            # Salvar apenas a região da face
            x, y, w, h = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            if face_roi.size > 0:
                img_path = os.path.join(data_dir, f"{person_name}_{count:03d}.jpg")
                cv2.imwrite(img_path, face_roi)
                print(f"✓ Imagem {count+1} salva")
                count += 1
                time.sleep(0.5)  # Pequena pausa entre capturas
                
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"Coleta concluída para {person_name}! {count} imagens salvas.")

# Função principal
def main():
    system = FaceRecognitionSystem()
    
    print("=== Sistema de Reconhecimento Facial ===")
    print("1. Coletar dados de treinamento")
    print("2. Treinar modelo")
    print("3. Reconhecimento em tempo real")
    print("4. Sair")
    
    while True:
        choice = input("\nEscolha uma opção (1-4): ").strip()
        
        if choice == '1':
            collect_training_data_interactive()
            
        elif choice == '2':
            if not os.path.exists("data") or len(os.listdir("data")) == 0:
                print("Erro: Diretório 'data' vazio. Colete dados primeiro.")
                continue
            
            system.collect_training_data("data")
            system.train_classifier()
            system.save_model()
            
        elif choice == '3':
            if not os.path.exists("face_recognition_model.pkl"):
                print("Erro: Modelo não encontrado. Treine o modelo primeiro.")
                continue
            
            system.load_model()
            cap = cv2.VideoCapture(0)
            
            print("Reconhecimento iniciado. Pressione 'q' para sair...")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Espelhar a imagem para efeito espelho
                frame = cv2.flip(frame, 1)
                
                # Reconhecer faces
                recognized_faces, boxes, confidences = system.recognize_faces(frame)
                
                # Desenhar resultados
                if recognized_faces:
                    result_frame = draw_recognition_results(frame, recognized_faces, boxes, confidences)
                else:
                    result_frame = frame
                    cv2.putText(result_frame, "Nenhuma face detectada", (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                cv2.imshow('Reconhecimento Facial - Pressione Q para sair', result_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            cap.release()
            cv2.destroyAllWindows()
            
        elif choice == '4':
            print("Saindo...")
            break
        
        else:
            print("Opção inválida. Tente novamente.")

if __name__ == "__main__":
    main()