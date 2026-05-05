import os
import json
import time
import psycopg2
from kafka import KafkaConsumer

def get_db_connection():
    return psycopg2.connect(
        host=os.getenv('DB_HOST', 'localhost'),
        port=os.getenv('DB_PORT', '5432'),
        dbname=os.getenv('DB_NAME', 'spam_db'),
        user=os.getenv('DB_USER', 'spam_user'),
        password=os.getenv('DB_PASSWORD', 'spam_password')
    )

def save_prediction(text, label, confidence):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO predictions (text, label, confidence) VALUES (%s, %s, %s)",
            (text, label, confidence)
        )
        conn.commit()
        cur.close()
        conn.close()
        print(f"✅ Сохранено в БД: {label} - {text[:50]}...")
    except Exception as e:
        print(f"⚠️ Ошибка сохранения в БД: {e}")

def main():
    # Ждём, пока Kafka запустится
    time.sleep(10)
    
    consumer = KafkaConsumer(
        os.getenv('KAFKA_TOPIC', 'spam_predictions'),
        bootstrap_servers=os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'kafka:9092'),
        group_id=os.getenv('CONSUMER_GROUP', 'spam_predictions_group'),
        value_deserializer=lambda v: json.loads(v.decode('utf-8')),
        auto_offset_reset='earliest'
    )
    
    print("✅ Kafka Consumer запущен, ожидание сообщений...")
    
    for message in consumer:
        data = message.value
        save_prediction(data['text'], data['label'], data['confidence'])
        print(f"📨 Получено из Kafka: {data['label']} (confidence: {data['confidence']:.3f})")

if __name__ == "__main__":
    main()