from flask import Flask, render_template, redirect, request, url_for, make_response, session, flash
from config import connect
from flask_mysqldb import MySQL
from flask_mail import Mail, Message
import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config.from_object(connect)
app.secret_key = 'your-secret-key'

mysql = MySQL(app)
mail = Mail(app)

# ---------------- File upload config ----------------
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
UPLOAD_FOLDER = 'static/images/profile_pic'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ================== Load Dataset ==================
df = pd.read_csv(
    "movies_metadata.csv",
    usecols=["title", "overview", "poster_path", "release_date", "vote_average", "vote_count", "genres"],
    low_memory=False,
    on_bad_lines="skip"
)

# Parse genres safely
def parse_genres(genres_str):
    try:
        genres_list = ast.literal_eval(genres_str)
        return [g['name'] for g in genres_list]
    except:
        return []

df['genres'] = df['genres'].apply(parse_genres)
df['overview'] = df['overview'].fillna('')
df = df.reset_index(drop=True)

# Unique genres list for dropdown
unique_genres = sorted({genre for sublist in df['genres'] for genre in sublist})

# ================== ML Recommendation Setup ==================
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['overview'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

def get_recommendations(title, top_n=8):
    # safer lookup (case-insensitive)
    title = title.lower()
    matches = indices[indices.index.str.lower() == title]
    if matches.empty:
        return []  # not found
    idx = matches.iloc[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # skip the movie itself
    movie_indices = [i[0] for i in sim_scores]
    return df.iloc[movie_indices].to_dict(orient='records')

# ================== AUTH ==================
@app.route('/sign', methods=['GET', 'POST'])
def sign_up():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        gender = request.form['gender']
        country = request.form['country']
        address = request.form['address']
        password = request.form['password']

        cur = mysql.connection.cursor()
        cur.execute('INSERT INTO users(name,email,gender,country,address,password,verified) VALUES(%s,%s,%s,%s,%s,%s,%s)',
                    (name, email, gender, country, address, password, False))
        mysql.connection.commit()
        cur.close()

        msg = Message(
            subject='Verify your Email',
            sender=app.config.get('MAIL_USERNAME'),
            recipients=[email]
        )
        msg.body = f'''
Hello {name},

Thank you for signing up!

Please verify your email by clicking the link below:
{url_for('verify_email', email=email, _external=True)}

Regards,
Your Flask App Team
'''
        try:
            mail.send(msg)
        except Exception as e:
            # if mail sending fails, still continue but log (don't crash)
            app.logger.warning(f"Failed to send verification email: {e}")

        # keep original behavior (cookie message)
        response = make_response(redirect(url_for('sign_up')))
        response.set_cookie('message', '✅ Signup successful. Check your email to verify!', max_age=3)
        return response

    return render_template('sign-up.html', unique_genres=unique_genres)

@app.route('/verify')
def verify_email():
    email = request.args.get('email')
    cur = mysql.connection.cursor()
    cur.execute("UPDATE users SET verified = TRUE WHERE email = %s", (email,))
    mysql.connection.commit()
    cur.close()

    response = make_response(render_template('login.html', unique_genres=unique_genres))
    response.set_cookie('message', '✅ Your email is now verified. You can log in.', max_age=3)
    return response

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        cur = mysql.connection.cursor()
        cur.execute("SELECT id, name, verified FROM users WHERE email=%s AND password=%s", (email, password))
        user = cur.fetchone()
        cur.close()

        if user:
            if not user[2]:
                response = make_response(redirect(url_for('login')))
                response.set_cookie('message', '⚠️ Please verify your email before logging in.', max_age=3)
                return response
            else:
                session['user_id'] = user[0]
                session['user_name'] = user[1]
                return redirect(url_for('dashboard'))
        else:
            response = make_response(redirect(url_for('login')))
            response.set_cookie('message', '❌ Invalid login credentials.', max_age=3)
            return response

    return render_template('login.html', unique_genres=unique_genres)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# ================== PAGES ==================
@app.route('/')
def index():
    return render_template('index.html', unique_genres=unique_genres)

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', unique_genres=unique_genres)

@app.route('/search', methods=['GET'])
def search():
    query = request.args.get('q', '').strip().lower()
    
    if query:
        # Search movies by title
        search_results = df[df['title'].str.lower().str.contains(query)].to_dict(orient='records')
        
        # Save the searched movie titles in session history
        history = session.get('search_history', [])
        for movie in search_results:
            title = movie['title']
            if title not in history:
                history.append(title)
        session['search_history'] = history

        # Add suggestions for each found movie based on genres
        for movie in search_results:
            movie_genres = set(movie.get('genres', []))
            suggestions = df[df['title'] != movie['title']]
            suggestions = suggestions[suggestions['genres'].apply(lambda g: bool(movie_genres & set(g)))]
            movie['suggestions'] = suggestions.head(10).to_dict(orient='records')
    else:
        search_results = []

    return render_template('search_page.html', search_results=search_results, query=query, unique_genres=unique_genres)


@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    cur = mysql.connection.cursor()

    cur.execute("SELECT name, email, gender, country, address, profile_pic FROM users WHERE id = %s", (user_id,))
    user = cur.fetchone()
    cur.close()

    if user:
        user_data = {
            'name': user[0],
            'email': user[1],
            'gender': user[2],
            'country': user[3],
            'address': user[4],
            'profile_pic': user[5]  
        }
        return render_template('profile.html', user=user_data, unique_genres=unique_genres)
    else:
        return "User not found", 404
    
@app.route('/update_profile', methods=['POST'])
def update_profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    name = request.form.get('name')
    gender = request.form.get('gender')
    country = request.form.get('country')
    address = request.form.get('address')

    profile_pic_filename = None

    if 'profile_picture' in request.files:
        file = request.files['profile_picture']
        if file and file.filename != "" and allowed_file(file.filename):
            filename = secure_filename(f"user_{user_id}_" + file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            profile_pic_filename = filename

    if not profile_pic_filename and 'profile_pic' in request.form:
    
        posted = request.form.get('profile_pic')
        if posted:
            profile_pic_filename = posted

    cur = mysql.connection.cursor()
    if profile_pic_filename:
        cur.execute("""
            UPDATE users 
            SET name=%s, gender=%s, country=%s, address=%s, profile_pic=%s
            WHERE id=%s
        """, (name, gender, country, address, profile_pic_filename, user_id))
    else:
        cur.execute("""
            UPDATE users 
            SET name=%s, gender=%s, country=%s, address=%s
            WHERE id=%s
        """, (name, gender, country, address, user_id))

    mysql.connection.commit()
    cur.close()

    flash("Profile updated successfully!", "success")
    return redirect(url_for('profile'))


# ================== GENRES ==================
@app.route('/genres/<genre_name>')
def genre_page(genre_name):
    genre_name = genre_name.strip().lower()
    # DO NOT re-split genres here; use parsed list from earlier
    if genre_name == "all":
        genre_movies = df.to_dict(orient='records')
    else:
        genre_movies = df[df['genres'].apply(lambda genres: any(g.lower() == genre_name for g in genres))].to_dict(orient='records')
    unique_genres_local = sorted({g for sublist in df['genres'] for g in sublist})
    return render_template('genres.html', genre_name=genre_name.title(), genre_movies=genre_movies, unique_genres=unique_genres_local)

# ================== RECOMMENDED ==================
@app.route('/recommended')
def recommended():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    history_titles = session.get('search_history', [])

    if history_titles:
        # Fetch all movies from history
        recommended_movies = df[df['title'].isin(history_titles)].to_dict(orient='records')
    else:
        recommended_movies = []

    return render_template('recommended.html', recommended_movies=recommended_movies, unique_genres=unique_genres)

# ================== MAIN ==================
if __name__ == '__main__':
    app.run(debug=True)
