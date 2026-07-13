import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import pandas as pd
import numpy as np
from textblob import TextBlob
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Conv1D, MaxPooling1D, Flatten, LSTM, Dense, Concatenate, Dropout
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

        self.product_tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
        self.review_tokenizer = Tokenizer(num_words=5000, oov_token="<OOV>")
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

        pages = ["home", "menu", "abstract", "algorithm", "example", "predict"]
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

    # Add background image
      try:
        from PIL import Image, ImageTk

        bg_image = Image.open("start.png")
        bg_image = bg_image.resize((1500, 700), Image.Resampling.LANCZOS)  # Updated resampling
        self.start_photo = ImageTk.PhotoImage(bg_image)
        #print("✅ Image loaded successfully!")

        bg_label = tk.Label(f, image=self.start_photo)
        bg_label.image = self.start_photo  # ✅ Prevent garbage collection
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
      except Exception as e:
        print("❌ Failed to load start.png:", e)

    # ✅ Proceed Button
      proceed_btn = tk.Button(f,text="Proceed", font=("Arial", 14), bg="#28a745", fg="white",
                            command=lambda: self.show_frame("menu"))
      proceed_btn.place(relx=0.5, rely=0.75, anchor="center")

    # ✅ Exit Button
      exit_btn = tk.Button(f,text="Exit", font=("Arial", 12), bg="#dc3545", fg="white",
                            command=self.root.quit)
      exit_btn.place(relx=0.5, rely=0.83, anchor="center")

    def create_menu(self):
      f = self.frames["menu"]
      for widget in f.winfo_children():
        widget.destroy()

    # 🖼️ Load and set background image
      try:
          bg_image = Image.open("customer.webp")
          bg_image = bg_image.resize((1600, 900))
          self.menu_bg_photo = ImageTk.PhotoImage(bg_image)
          bg_label = tk.Label(f, image=self.menu_bg_photo)
          bg_label.place(x=0, y=0, relwidth=1, relheight=1)
      except Exception as e:
          print("❌ Failed to load background image in menu:", e)
      tk.Label(f, text="Main Menu", font=("Arial", 20), fg="white", bg="#3670AB").pack(pady=20)

      options = [("Login & Predict", "predict"),
                   ("Abstract", "abstract"),
                   ("Algorithm", "algorithm"),
                   ("Example", "example")]

      for label, page in options:
            tk.Button(f, text=label, font=("Arial", 14), bg="#4809E9", fg="white", width=30,
                      command=lambda p=page: self.show_frame(p)).pack(pady=10)

      tk.Button(f, text="Back", bg="#FDFDFD", fg="black", command=lambda: self.show_frame("home")).pack(pady=20)

    def create_abstract(self):
        self._create_text_page("abstract", "Abstract", 
            """
            Customer segmentation using CNN & RNN helps businesses understand their 
            customers better by identifying distinct groups based on behavior, preferences,
            and demographics. By analyzing large datasets, companies can uncover hidden
            patterns that traditional methods might miss. This allows for more personalized
            marketing strategies, ensuring that the right message reaches the right audience.
            Segmentation can be based on factors such as purchasing habits, customer loyalty,
            geographic location, or online activity, helping businesses tailor their offerings
            to different customer needs. Personalized promotions targeted advertisements,and
            customized product recommendations become more effective, leading to higher customer 
            satisfaction and retention.  

        """)

    def create_algorithm(self):
        self._create_text_page("algorithm", "Algorithm", """
              STEP-1--->Data Collection: Gather customer data, including purchase history, browsing
              behavior,social media interactions, and image uploads . It collects sequential data 
              such as transaction timelines, product views, and engagement history.
                                
              STEP-2--->Data Preprocessing: Clean and normalize structured data (e.g., age, income).
              Convert unstructured data (e.g., images) into a format suitable for CNNs and RNNs. 
              Tokenize and embed textual data like customer reviews or chat interactions for RNN processing.
                               
              STEP-3--->Feature Extraction : 
              CNN for Image & Spatial Data: Extract visual patterns from product images
              customer-uploaded images, or brand interactions.
              RNN for Sequential Data: Identify temporal patterns in customer purchase history,
              clicks, and interactions.
            
               STEP-4--->Model Selection & Training: Use CNNs to segment customers based on visual 
               patterns and product preferences. Use RNNs (LSTM/GRU) to classify customers based on 
               behavioural sequences like purchase frequency, product views, and churn probability.
               Train models on historical data to improve accuracy.
                               
               STEP-5--->Customer Segmentation & Clustering : Apply clustering techniques 
               (e.g., K-Means, hierarchical clustering) on CNN/RNN-generated feature vectors to
               form meaningful customer segments . Label customer segments based on insights, 
               such as "Frequent Buyers," "One-Time Shoppers," or "Luxury Customers."


        """)

    def create_example(self):
        self._create_text_page("example", "Example", """
Manually input values into the fields shown:

Name: John Doe

Age: 35

Gender: Male

Mobile: 9876543210

Income: 75000

Mostly Visited: 4

Purchase Frequency: 5

Amount Spent: 20000

Product Category: Electronics

Review Text: "Excellent service, fast delivery."

✅ Predicted: High Spender
        """)

    
    def _create_text_page(self, key, title, content):
      f = self.frames[key]
      for widget in f.winfo_children():
        widget.destroy()

       # 🖼️ Load and display the background image
      try:
        bg_image = Image.open("customer.webp")
        bg_image = bg_image.resize((1600, 900))  # Resize to fit your window
        self.bg_photo = ImageTk.PhotoImage(bg_image)  # Keep reference!
        bg_label = tk.Label(f, image=self.bg_photo)
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
      except Exception as e:
        print("❌ Failed to load background image:", e)

    # ✅ Then place other widgets on top
      tk.Label(f, text=title, font=("Arial", 20), fg="yellow", bg="#000000").pack(pady=20)

      text = scrolledtext.ScrolledText(f, wrap=tk.WORD, font=("Arial", 14),
                                     bg="white", fg="black", width=80, height=20)
      text.insert(tk.END, content)
      text.config(state='disabled')
      text.pack(pady=10)

      tk.Button(f, text="Back", command=lambda: self.show_frame("menu")).pack(pady=10)

  
    def create_predict(self):
      f = self.frames["predict"]
      for widget in f.winfo_children():
        widget.destroy()
      try:
        bg_image = Image.open("customer.webp")  # Replace with your actual image path
        bg_image = bg_image.resize((1600, 900))  # Resize to fit your window
        self.bg_predict_img = ImageTk.PhotoImage(bg_image)
        bg_label = tk.Label(f, image=self.bg_predict_img)
        bg_label.place(x=0, y=0, relwidth=1, relheight=1)
      except Exception as e:
        print("❌ Failed to load background image:", e)

      tk.Label(f, text="Customer Data Entry", font=("Arial", 18), fg="white", bg="#003366").pack(pady=10)

      # Frame for form fields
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
        ("Review Text", self.review_var)
     ]

      for i, (label, var) in enumerate(fields):
        tk.Label(form_frame, text=f"{label}:", font=("Arial", 16), fg="white", bg="#003366", anchor="w", width=25).grid(row=i, column=0, sticky="w", padx=10, pady=5)
        tk.Entry(form_frame, textvariable=var, width=40).grid(row=i, column=1, padx=10, pady=5)

      # Buttons below the form
      button_frame = tk.Frame(f, bg="#003366")
      button_frame.pack(pady=15)

      tk.Button(button_frame, text="Upload CSV & Train", command=self.load_csv, bg="#28a745", fg="white", width=20).grid(row=0, column=0, padx=10)
      tk.Button(button_frame, text="Predict Segment", command=self.predict_segment, bg="#ffc107", fg="black", width=20).grid(row=0, column=1, padx=10)

      # Result Label
      self.result_label = tk.Label(f, text="", font=("Arial", 14), bg="#003366", fg="lightgreen")

      self.result_label.pack(pady=10)
      self.root.lift()
      self.root.attributes('-topmost', True)
      self.root.after_idle(self.root.attributes, '-topmost', False)


     # Back Button
      tk.Button(f, text="Back", command=lambda: self.show_frame("menu"), bg="gray", fg="white", width=15).pack(pady=10)


    def load_csv(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not file_path:
            return

        try:
            self.df = pd.read_csv(file_path, encoding='ISO-8859-1')
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        self.df['SentimentScore'] = self.df['ReviewText'].apply(lambda t: TextBlob(str(t)).sentiment.polarity * 10)
        self.df['Label'] = self.df['SentimentScore'].apply(lambda s: 2 if s > 2 else 1 if s > 0 else 0)

        self.product_tokenizer.fit_on_texts(self.df['ProductCategory'].astype(str))
        self.review_tokenizer.fit_on_texts(self.df['ReviewText'].astype(str))

        p_seq = self.product_tokenizer.texts_to_sequences(self.df['ProductCategory'].astype(str))
        r_seq = self.review_tokenizer.texts_to_sequences(self.df['ReviewText'].astype(str))

        self.product_padded = pad_sequences(p_seq, maxlen=10, padding='post')
        self.review_padded = pad_sequences(r_seq, maxlen=100, padding='post')
        self.num_features = self.scaler.fit_transform(self.df[['Income', 'PurchaseFrequency', 'SentimentScore']])
        self.y = to_categorical(self.df['Label'], num_classes=3)

        self.train_model()
        messagebox.showinfo("Training", "✅ Model trained successfully!")

    def train_model(self):
        X_train_prod, _, X_train_review, _, X_train_num, _, y_train, _ = train_test_split(
            self.product_padded, self.review_padded, self.num_features, self.y, test_size=0.2)

        input_prod = Input(shape=(10,))
        x1 = Embedding(1000, 32)(input_prod)
        x1 = Conv1D(64, 3, activation='relu')(x1)
        x1 = MaxPooling1D(2)(x1)
        x1 = Flatten()(x1)

        input_review = Input(shape=(100,))
        x2 = Embedding(5000, 64)(input_review)
        x2 = LSTM(64)(x2)

        input_num = Input(shape=(3,))
        x3 = Dense(16, activation='relu')(input_num)

        merged = Concatenate()([x1, x2, x3])
        x = Dense(64, activation='relu')(merged)
        x = Dropout(0.3)(x)
        out = Dense(3, activation='softmax')(x)

        self.model = Model(inputs=[input_prod, input_review, input_num], outputs=out)
        self.model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        self.model.fit([X_train_prod, X_train_review, X_train_num], y_train, epochs=10, batch_size=32, verbose=0)

    def predict_segment(self):
        if not self.model:
            messagebox.showwarning("Warning", "Train the model first!")
            return

        income = self.income_var.get()
        freq = self.freq_var.get()
        cat = self.cat_var.get()
        review = self.review_var.get()
        sentiment = TextBlob(review).sentiment.polarity * 10

        p_seq = pad_sequences(self.product_tokenizer.texts_to_sequences([cat]), maxlen=10, padding='post')
        r_seq = pad_sequences(self.review_tokenizer.texts_to_sequences([review]), maxlen=100, padding='post')
        features = self.scaler.transform([[income, freq, sentiment]])

        pred = self.model.predict([p_seq, r_seq, features], verbose=0)
        label = np.argmax(pred)

        labels = {0: "Low Spender", 1: "Moderate Spender", 2: "High Spender"}
        self.result_label.config(text=f"📊 Predicted Segment: {labels[label]}")
         # 🎯 Show suggestion message
        if labels == 0:
          messagebox.showinfo("Suggestion", "🟡 Low Spender:\nTry offering small discounts and loyalty rewards to encourage more purchases.")
        elif labels == 1:
          messagebox.showinfo("Suggestion", "🟠 Moderate Spender:\nEngage them with personalized offers and product bundles to increase their value.")
        elif labels == 2:
          messagebox.showinfo("Suggestion", "🟢 High Spender:\nFocus on premium services, early access, and exclusive perks to retain loyalty.")
# Launch the application
if __name__ == "__main__":
    root = tk.Tk()
    app = CombinedGUI(root)
    root.mainloop()
