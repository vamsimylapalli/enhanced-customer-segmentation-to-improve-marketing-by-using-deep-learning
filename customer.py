import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

import pandas as pd
import numpy as np
from textblob import TextBlob

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Embedding,
    Conv1D,
    MaxPooling1D,
    Flatten,
    LSTM,
    Dense,
    Concatenate,
    Dropout,
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

from PIL import Image, ImageTk


class CombinedGUI:

    def __init__(self, root):
        self.root = root
        self.root.title("Customer Segmentation System")
        self.root.geometry("1000x700")

        self.scaler = MinMaxScaler()

        self.product_tokenizer = Tokenizer(
            num_words=1000,
            oov_token="<OOV>"
        )

        self.review_tokenizer = Tokenizer(
            num_words=5000,
            oov_token="<OOV>"
        )

        self.df = None
        self.model = None

        self.setup_variables()
        self.create_frames()

        self.show_frame("home")

    def setup_variables(self):

        self.name_var = tk.StringVar()
        self.age_var = tk.IntVar()
        self.gender_var = tk.StringVar()
        self.mobile_var = tk.IntVar()

        self.income_var = tk.DoubleVar()
        self.mostly_visited_var = tk.IntVar()
        self.freq_var = tk.IntVar()
        self.amount_spent_var = tk.IntVar()

        self.cat_var = tk.StringVar()
        self.review_var = tk.StringVar()

    def create_frames(self):

        self.frames = {}

        pages = [
            "home",
            "menu",
            "abstract",
            "algorithm",
            "example",
            "predict",
        ]

        for page in pages:
            frame = tk.Frame(self.root, bg="#0C7EE8")
            frame.place(relwidth=1, relheight=1)
            self.frames[page] = frame

        self.create_home()
        self.create_menu()
        self.create_abstract()
        self.create_algorithm()
        self.create_example()
        self.create_predict()

    def show_frame(self, name):

        for frame in self.frames.values():
            frame.place_forget()
        self.frames[name].place(relwidth=1, relheight=1) 
    def create_home(self):
        f = self.frames["home"]

        for widget in f.winfo_children():
            widget.destroy()

        try:
            bg_image = Image.open("start.png")
            bg_image = bg_image.resize((1500, 700), Image.Resampling.LANCZOS)

            self.start_photo = ImageTk.PhotoImage(bg_image)

            bg_label = tk.Label(f, image=self.start_photo)
            bg_label.image = self.start_photo
            bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        except Exception as e:
            print("Failed to load start.png:", e)
            f.configure(bg="#0C7EE8")

        proceed_btn = tk.Button(
            f,
            text="Proceed",
            font=("Arial", 14),
            bg="#28a745",
            fg="white",
            command=lambda: self.show_frame("menu")
        )
        proceed_btn.place(relx=0.5, rely=0.75, anchor="center")

        exit_btn = tk.Button(
            f,
            text="Exit",
            font=("Arial", 12),
            bg="#dc3545",
            fg="white",
            command=self.root.quit
        )
        exit_btn.place(relx=0.5, rely=0.83, anchor="center")

    def create_menu(self):

        f = self.frames["menu"]

        for widget in f.winfo_children():
            widget.destroy()

        try:
            bg_image = Image.open("customer.webp")
            bg_image = bg_image.resize((1600, 900))

            self.menu_bg_photo = ImageTk.PhotoImage(bg_image)

            bg_label = tk.Label(f, image=self.menu_bg_photo)
            bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        except Exception as e:
            print("Failed to load menu background:", e)
            f.configure(bg="#3670AB")

        tk.Label(
            f,
            text="Main Menu",
            font=("Arial", 20),
            fg="white",
            bg="#3670AB"
        ).pack(pady=20)

        options = [
            ("Login & Predict", "predict"),
            ("Abstract", "abstract"),
            ("Algorithm", "algorithm"),
            ("Example", "example"),
        ]

        for text, page in options:
            tk.Button(
                f,
                text=text,
                font=("Arial", 14),
                width=30,
                bg="#4809E9",
                fg="white",
                command=lambda p=page: self.show_frame(p)
            ).pack(pady=10)

        tk.Button(
            f,
            text="Back",
            command=lambda: self.show_frame("home")
        ).pack(pady=20)

    def _create_text_page(self, key, title, content):

        f = self.frames[key]

        for widget in f.winfo_children():
            widget.destroy()

        try:
            bg_image = Image.open("customer.webp")
            bg_image = bg_image.resize((1600, 900))

            self.bg_photo = ImageTk.PhotoImage(bg_image)

            bg_label = tk.Label(f, image=self.bg_photo)
            bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        except Exception as e:
            print("Background image error:", e)
            f.configure(bg="#003366")

        tk.Label(
            f,
            text=title,
            font=("Arial", 20),
            fg="yellow",
            bg="#003366"
        ).pack(pady=20)

        text = scrolledtext.ScrolledText(
            f,
            wrap=tk.WORD,
            width=80,
            height=20,
            font=("Arial", 14)
        )

        text.insert(tk.END, content)
        text.config(state="disabled")
        text.pack(pady=10)

        tk.Button(
            f,
            text="Back",
            command=lambda: self.show_frame("menu")
        ).pack(pady=10)

    def create_example(self):

        example = """
Manually input the following values:

Name: John Doe
Age: 35
Gender: Male
Mobile: 9876543210
Income: 75000
Mostly Visited: 4
Purchase Frequency: 5
Amount Spent: 20000
Product Category: Electronics

Review:
Excellent service, fast delivery.

Predicted Segment:
High Spender
"""

        self._create_text_page(
            "example",
            "Example",
            example
        )

    def create_abstract(self):

        abstract = """
Customer segmentation is a machine learning technique that groups customers according to their purchasing behaviour.

This project combines:

• Product category
• Customer review text
• Numerical customer information

The review text is analysed using TextBlob sentiment analysis.

A hybrid deep learning model consisting of CNN and LSTM is trained to classify customers into:

• Low Spender
• Moderate Spender
• High Spender

The application provides an easy-to-use Tkinter interface for prediction.
"""

        self._create_text_page(
            "abstract",
            "Abstract",
            abstract
        )

    def create_algorithm(self):

        algorithm = """
Algorithm

1. Upload CSV dataset.
2. Read customer information.
3. Calculate sentiment using TextBlob.
4. Tokenize Product Category.
5. Tokenize Review Text.
6. Normalize numerical features.
7. Train CNN + LSTM hybrid model.
8. Accept user input.
9. Predict customer segment.
10. Display result.
"""

        self._create_text_page(
            "algorithm",
            "Algorithm",
            algorithm
        )
    def create_predict(self):
        f = self.frames["predict"]

        # Clear existing widgets
        for widget in f.winfo_children():
            widget.destroy()

        # Background image
        try:
            bg_image = Image.open("customer.webp")
            bg_image = bg_image.resize((1600, 900))

            self.bg_predict_img = ImageTk.PhotoImage(bg_image)

            bg_label = tk.Label(f, image=self.bg_predict_img)
            bg_label.place(x=0, y=0, relwidth=1, relheight=1)

        except Exception as e:
            print("Failed to load background image:", e)
            f.configure(bg="#003366")

        # Heading
        tk.Label(
            f,
            text="Customer Data Entry",
            font=("Arial", 18, "bold"),
            fg="white",
            bg="#003366"
        ).pack(pady=10)

        # Form Frame
        form_frame = tk.Frame(f, bg="#003366")
        form_frame.pack(pady=10)

        fields = [
            ("Name", self.name_var),
            ("Age", self.age_var),
            ("Gender", self.gender_var),
            ("Mobile", self.mobile_var),
            ("Income", self.income_var),
            ("Mostly Visited", self.mostly_visited_var),
            ("Purchase Frequency", self.freq_var),
            ("Amount Spent", self.amount_spent_var),
            ("Product Category", self.cat_var),
            ("Review Text", self.review_var),
        ]

        for i, (label, var) in enumerate(fields):

            tk.Label(
                form_frame,
                text=f"{label}:",
                font=("Arial", 14),
                fg="white",
                bg="#003366",
                anchor="w",
                width=22
            ).grid(row=i, column=0, padx=10, pady=5, sticky="w")

            tk.Entry(
                form_frame,
                textvariable=var,
                width=40
            ).grid(row=i, column=1, padx=10, pady=5)

        # Button Frame
        button_frame = tk.Frame(f, bg="#003366")
        button_frame.pack(pady=15)

        tk.Button(
            button_frame,
            text="Upload CSV & Train",
            command=self.load_csv,
            bg="#28a745",
            fg="white",
            width=20
        ).grid(row=0, column=0, padx=10)

        tk.Button(
            button_frame,
            text="Predict Segment",
            command=self.predict_segment,
            bg="#ffc107",
            fg="black",
            width=20
        ).grid(row=0, column=1, padx=10)

        # Result Label
        self.result_label = tk.Label(
            f,
            text="",
            font=("Arial", 14, "bold"),
            fg="lightgreen",
            bg="#003366"
        )
        self.result_label.pack(pady=10)

        # Bring window to front
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after_idle(
            lambda: self.root.attributes("-topmost", False)
        )

        # Back Button
        tk.Button(
            f,
            text="Back",
            command=lambda: self.show_frame("menu"),
            bg="gray",
            fg="white",
            width=15
        ).pack(pady=10)
    def load_csv(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV Files", "*.csv")]
        )

        if not file_path:
            return

        try:
            self.df = pd.read_csv(file_path, encoding="ISO-8859-1")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        # Check required columns
        required_columns = [
            "ProductCategory",
            "ReviewText",
            "Income",
            "PurchaseFrequency",
        ]

        missing = [col for col in required_columns if col not in self.df.columns]

        if missing:
            messagebox.showerror(
                "Missing Columns",
                f"The following columns are missing:\n{', '.join(missing)}"
            )
            return

        # Calculate sentiment score
        self.df["SentimentScore"] = self.df["ReviewText"].astype(str).apply(
            lambda t: TextBlob(t).sentiment.polarity * 10
        )

        # Create labels
        self.df["Label"] = self.df["SentimentScore"].apply(
            lambda s: 2 if s > 2 else (1 if s > 0 else 0)
        )

        # Fit tokenizers
        self.product_tokenizer.fit_on_texts(
            self.df["ProductCategory"].astype(str)
        )

        self.review_tokenizer.fit_on_texts(
            self.df["ReviewText"].astype(str)
        )

        # Product sequences
        product_seq = self.product_tokenizer.texts_to_sequences(
            self.df["ProductCategory"].astype(str)
        )

        # Review sequences
        review_seq = self.review_tokenizer.texts_to_sequences(
            self.df["ReviewText"].astype(str)
        )

        # Padding
        self.product_padded = pad_sequences(
            product_seq,
            maxlen=10,
            padding="post"
        )

        self.review_padded = pad_sequences(
            review_seq,
            maxlen=100,
            padding="post"
        )

        # Numerical features
        self.num_features = self.scaler.fit_transform(
            self.df[
                [
                    "Income",
                    "PurchaseFrequency",
                    "SentimentScore",
                ]
            ]
        )

        # Output labels
        self.y = to_categorical(
            self.df["Label"],
            num_classes=3
        )

        # Train model
        self.train_model()

        messagebox.showinfo(
            "Training",
            "Model trained successfully!"
        )
    def train_model(self):

        (
            X_train_prod,
            X_test_prod,
            X_train_review,
            X_test_review,
            X_train_num,
            X_test_num,
            y_train,
            y_test,
        ) = train_test_split(
            self.product_padded,
            self.review_padded,
            self.num_features,
            self.y,
            test_size=0.2,
            random_state=42,
        )

        # Product branch (CNN)
        input_prod = Input(shape=(10,))

        x1 = Embedding(
            input_dim=1000,
            output_dim=32,
            input_length=10,
        )(input_prod)

        x1 = Conv1D(
            filters=64,
            kernel_size=3,
            activation="relu",
        )(x1)

        x1 = MaxPooling1D(pool_size=2)(x1)

        x1 = Flatten()(x1)

        # Review branch (LSTM)
        input_review = Input(shape=(100,))

        x2 = Embedding(
            input_dim=5000,
            output_dim=64,
            input_length=100,
        )(input_review)

        x2 = LSTM(64)(x2)

        # Numerical branch
        input_num = Input(shape=(3,))

        x3 = Dense(
            16,
            activation="relu",
        )(input_num)

        # Merge all branches
        merged = Concatenate()([x1, x2, x3])

        x = Dense(
            64,
            activation="relu",
        )(merged)

        x = Dropout(0.3)(x)

        output = Dense(
            3,
            activation="softmax",
        )(x)

        self.model = Model(
            inputs=[
                input_prod,
                input_review,
                input_num,
            ],
            outputs=output,
        )

        self.model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )

        self.model.fit(
            [
                X_train_prod,
                X_train_review,
                X_train_num,
            ],
            y_train,
            epochs=10,
            batch_size=32,
            verbose=0,
        )

        # Optional evaluation
        loss, accuracy = self.model.evaluate(
            [
                X_test_prod,
                X_test_review,
                X_test_num,
            ],
            y_test,
            verbose=0,
        )

        print(f"Model Accuracy: {accuracy:.4f}")
    def predict_segment(self):

        if self.model is None:
            messagebox.showwarning(
                "Warning",
                "Please train the model first by uploading a CSV file."
            )
            return

        try:
            income = float(self.income_var.get())
            freq = float(self.freq_var.get())
            category = self.cat_var.get().strip()
            review = self.review_var.get().strip()

            # Sentiment score
            sentiment = TextBlob(review).sentiment.polarity * 10

            # Product sequence
            product_seq = self.product_tokenizer.texts_to_sequences([category])
            product_seq = pad_sequences(
                product_seq,
                maxlen=10,
                padding="post"
            )

            # Review sequence
            review_seq = self.review_tokenizer.texts_to_sequences([review])
            review_seq = pad_sequences(
                review_seq,
                maxlen=100,
                padding="post"
            )

            # Numerical features
            features = self.scaler.transform(
                [[income, freq, sentiment]]
            )

            # Prediction
            prediction = self.model.predict(
                [product_seq, review_seq, features],
                verbose=0
            )

            label = np.argmax(prediction)

            labels = {
                0: "Low Spender",
                1: "Moderate Spender",
                2: "High Spender",
            }

            self.result_label.config(
                text=f"📊 Predicted Segment: {labels[label]}"
            )

            # Suggestions
            if label == 0:
                messagebox.showinfo(
                    "Suggestion",
                    "🟡 Low Spender\n\n"
                    "Offer small discounts, reward points, and "
                    "introductory offers to encourage more purchases."
                )

            elif label == 1:
                messagebox.showinfo(
                    "Suggestion",
                    "🟠 Moderate Spender\n\n"
                    "Provide personalized recommendations, "
                    "combo offers, and seasonal discounts."
                )

            elif label == 2:
                messagebox.showinfo(
                    "Suggestion",
                    "🟢 High Spender\n\n"
                    "Offer premium memberships, exclusive products, "
                    "VIP services, and early-access benefits."
                )

        except Exception as e:
            messagebox.showerror(
                "Prediction Error",
                str(e)
            )


# ===========================
# Main Program
# ===========================

if __name__ == "__main__":

    root = tk.Tk()

    app = CombinedGUI(root)

    root.mainloop()


