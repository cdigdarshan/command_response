import csv
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from src.module3_preprocessing import preprocess_text

DATASET_PATH = "data/annotated_commands.csv"

def generate_dataset():
    os.makedirs("data", exist_ok=True)

    times = [
        "5 AM", "5:30 AM", "6 AM", "6:15 AM", "6:30 AM", "6:45 AM",
        "7 AM", "7:15 AM", "7:30 AM", "8 AM", "8:30 AM", "9 AM",
        "9:30 AM", "10 AM", "11 AM", "12 PM", "1 PM", "2 PM",
        "3 PM", "4 PM", "5 PM", "6 PM", "7 PM", "7:30 PM",
        "8 PM", "8:30 PM", "9 PM", "10 PM", "10:30 PM", "11 PM"
    ]
    alarm_templates = [
        "Set an alarm for {}", "Wake me up at {}", "Please set alarm for {}",
        "Set my alarm at {}", "Create an alarm for {}"
    ]

    artists = [
        "Arijit Singh", "Zubeen Garg", "Shreya Ghoshal", "Sonu Nigam", "A R Rahman",
        "Atif Aslam", "Kishore Kumar", "Lata Mangeshkar", "KK", "Mohit Chauhan",
        "Papon", "Sunidhi Chauhan", "Shaan", "Udit Narayan", "Alka Yagnik",
        "Jubin Nautiyal", "Neha Kakkar", "Darshan Raval", "Armaan Malik", "Vishal Mishra",
        "Kumar Sanu", "Hariharan", "Shankar Mahadevan", "Sukhwinder Singh", "Lucky Ali",
        "Adnan Sami", "B Praak", "Diljit Dosanjh", "Badshah", "Amit Trivedi"
    ]
    music_templates = [
        "Play music by {}", "Play songs by {}", "Please play tracks by {}",
        "Start playing music by {}", "Play some songs by {}"
    ]

    locations = [
        "Tezpur", "Guwahati", "Jorhat", "Dibrugarh", "Silchar",
        "Nagaon", "Tinsukia", "Sivasagar", "Goalpara", "Duliajan",
        "Shillong", "Delhi", "Mumbai", "Kolkata", "Chennai",
        "Bangalore", "Hyderabad", "Pune", "Jaipur", "Lucknow",
        "Patna", "Bhopal", "Indore", "Chandigarh", "Kochi",
        "Surat", "Ahmedabad", "Goa", "Shimla", "Darjeeling"
    ]
    weather_templates = [
        "What is the weather in {}?", "Check the weather in {}", "How is the weather in {}?",
        "Tell me the temperature in {}", "What is the forecast in {}?"
    ]

    contacts = [
        "Rohan", "Priya", "Rahul", "Ananya", "Vikram",
        "Sneha", "Amit", "Neha", "Karan", "Pooja",
        "Arjun", "Divya", "Siddharth", "Meera", "Varun",
        "Kavita", "Rajesh", "Sunita", "Manish", "Swati",
        "Abhishek", "Nisha", "Gaurav", "Ritu", "Deepak",
        "Anjali", "Harsh", "Preeti", "Nikhil", "Shweta"
    ]
    call_templates = [
        "Call {}", "Please call {}", "Dial {}", "Make a call to {}", "Phone {}"
    ]

    rows = []
    sample_id = 1
    speakers = [f"Speaker_{i}" for i in range(1, 9)]

    for i, t in enumerate(times):
        utterance = alarm_templates[i % len(alarm_templates)].format(t)
        rows.append([sample_id, f"alarm_{sample_id:03d}.wav", speakers[i % 8], utterance, "Set alarm", "Time", t])
        sample_id += 1

    for i, a in enumerate(artists):
        utterance = music_templates[i % len(music_templates)].format(a)
        rows.append([sample_id, f"music_{sample_id:03d}.wav", speakers[i % 8], utterance, "Play music", "Artist", a])
        sample_id += 1

    for i, loc in enumerate(locations):
        utterance = weather_templates[i % len(weather_templates)].format(loc)
        rows.append([sample_id, f"weather_{sample_id:03d}.wav", speakers[i % 8], utterance, "Weather query", "Location", loc])
        sample_id += 1

    for i, c in enumerate(contacts):
        utterance = call_templates[i % len(call_templates)].format(c)
        rows.append([sample_id, f"call_{sample_id:03d}.wav", speakers[i % 8], utterance, "Make call", "Contact", c])
        sample_id += 1

    with open(DATASET_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "audio_file", "speaker_id", "utterance", "intent", "slot_type", "slot_value"])
        writer.writerows(rows)

def load_dataset():
    if not os.path.exists(DATASET_PATH):
        generate_dataset()
    df = pd.read_csv(DATASET_PATH)
    df["cleaned_text"] = df["utterance"].apply(preprocess_text)
    train_df, test_df = train_test_split(
        df, test_size=0.25, random_state=42, stratify=df["intent"]
    )
    return df, train_df, test_df

df, train_df, test_df = load_dataset()
