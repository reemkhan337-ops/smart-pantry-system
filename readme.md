# Smart Pantry Planner — Setup Guide

## 1. Install dependencies
```
pip install -r requirements.txt
```

## 2. Run the app
```
python app.py
```
App khulega: `http://127.0.0.1:5000/`

---

## 3. Email Expiry Alert Feature Setup (Gmail SMTP)

Naya feature: Dashboard pe **"📧 Email Me Expiry Alert"** button hai. Is se aap ke
expiring/expired pantry items ka email aap ke registered email address pe chala jata hai.

### Gmail App Password kaise banayen:
1. Apne Google Account me jayen: https://myaccount.google.com/security
2. **2-Step Verification** ON karen (agar pehle se on nahi hai).
3. Search bar me "App Passwords" type karen, ya direct: https://myaccount.google.com/apppasswords
4. App name likhen (e.g. "Smart Pantry Planner") aur **Create** karen.
5. Google aap ko 16-digit password dega (spaces ke bina copy karen).

### Environment variables set karen (terminal me, app run karne se pehle):

**Windows (Command Prompt):**
```
set MAIL_USERNAME=youremail@gmail.com
set MAIL_APP_PASSWORD=your16digitapppassword
python app.py
```

**macOS / Linux:**
```
export MAIL_USERNAME=youremail@gmail.com
export MAIL_APP_PASSWORD=your16digitapppassword
python app.py
```

⚠️ **Apna real Gmail password kabhi `app.py` me na likhen.** Sirf App Password
environment variable me rakhen.

Agar `MAIL_APP_PASSWORD` set nahi hai, button click karne pe error aayega:
"Email not configured. Set MAIL_USERNAME and MAIL_APP_PASSWORD env vars."

---

## 4. New Pages Added
- `/` — Landing page (public)
- `/about` — About Us page
- `/contact` — Contact Us page (saves messages to DB)
- `/dashboard` — Main pantry app (login required, was previously at `/`)
- `/login`, `/register` — Auth pages (register now also asks for email)

## 5. Database Note
Naya `email` column User table me add hua hai aur `ContactMessage` table bhi naya hai.
Agar aap purani `pantry.db` use kar rahe hain, usay delete kar dein (ya naya schema
banane ke liye) taake naye columns create ho sakein — app pehli baar run hone par
khud `db.create_all()` se tables bana legi.
