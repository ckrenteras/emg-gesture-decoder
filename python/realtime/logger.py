import serial
import csv
import os

SERIAL_PORT = "/dev/cu.usbmodem202636001"
BAUD_RATE = 115200

GESTURE = 'peace'
CLASS = 4

SUBJECT = 1
TRIAL = 15

ARM = 'left'
# 'c' = single channel recordings, 'd' = two channel (adc1, adc2)
FILE_SUFFIX = 'd'
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, 'data', 'my_data', 'subject_one', 'individual_files', f'{GESTURE}_subject_{SUBJECT}_{ARM}_trial_{TRIAL:02d}{FILE_SUFFIX}.csv')

if os.path.exists(OUTPUT_PATH):
    raise FileExistsError(f'{OUTPUT_PATH} already exists. Change TRIAL or delete the file first')

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

print(f'Connecting to Teensy at port: {SERIAL_PORT}')
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

with open(OUTPUT_PATH, mode='w', newline='') as file:
    writer = csv.writer(file)
    print(f"Writing data to file {OUTPUT_PATH}. Press ctrl+c to stop program")

    try:
        num_cols = None  # set from the Teensy's header line

        while True:
            line = ser.readline().decode('utf-8', errors='ignore').strip()

            if not line:
                continue

            data = line.split(',')
            if data[0] =='sample':
                num_cols = len(data)
                writer.writerow(data + ['gesture', 'class', 'subject', 'trial'])
                print(data + ['gesture', 'class', 'subject', 'trial'])
                continue

            if num_cols is None:
                # the header is only printed once, at Teensy startup
                print("No header seen yet, reset the Teensy so it re-sends it. Skipping row")
                continue

            if len(data) != num_cols:
                print(f"Malformed data. Skipping: {line}")
                continue 

            print(data)
            writer.writerow(data + [GESTURE, CLASS, SUBJECT, TRIAL])


    except KeyboardInterrupt:
        print('\n Logging stopped. Filed saved')
    finally:
        ser.close()