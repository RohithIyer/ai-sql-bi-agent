from flask import Flask, request, jsonify
from flask_cors import CORS
import openai
import os
import json
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime
import tempfile
import traceback
import re
import requests
from io import BytesIO

app = Flask(__name__)
CORS(app)

# Set your OpenAI API key
openai.api_key = os.getenv('OPENAI_API_KEY', 'your-api-key-here')

# Global variable to store uploaded data
uploaded_data = {}
current_db_path = None

def convert_numpy_types(obj):
    """Convert NumPy types to Python native types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        if np.isnan(obj):
            return None  # Convert NaN to None for JSON compatibility
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif pd.isna(obj):  # Handle pandas NaN/NaT
        return None
    return obj

def create_table_from_df(df, table_name='uploaded_data'):
    """Create SQLite table from pandas DataFrame"""
    global current_db_path
    
    # Create a temporary SQLite database
    temp_db = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.db')
    temp_db.close()
    current_db_path = temp_db.name
    
    # Connect to SQLite and create table
    conn = sqlite3.connect(current_db_path)
    df.to_sql(table_name, conn, if_exists='replace', index=False)
    conn.close()
    
    return current_db_path

def get_schema_from_df(df, table_name='uploaded_data'):
    """Extract schema information from DataFrame"""
    schema = {
        'tables': [{
            'name': table_name,
            'columns': []
        }]
    }
    
    for col in df.columns:
        dtype = str(df[col].dtype)
        sql_type = 'VARCHAR(255)'
        
        if 'int' in dtype:
            sql_type = 'INTEGER'
        elif 'float' in dtype:
            sql_type = 'DECIMAL'
        elif 'datetime' in dtype:
            sql_type = 'DATETIME'
        elif 'bool' in dtype:
            sql_type = 'BOOLEAN'
        
        # Add column statistics
        col_info = {
            'name': col,
            'type': sql_type,
            'nullable': bool(df[col].isnull().any()),  # Convert numpy bool to Python bool
            'unique_values': int(df[col].nunique())    # Convert to int
        }
        
        # Add numeric statistics if applicable
        if df[col].dtype in ['int64', 'float64']:
            col_info['min'] = float(df[col].min()) if not pd.isna(df[col].min()) else None
            col_info['max'] = float(df[col].max()) if not pd.isna(df[col].max()) else None
            col_info['mean'] = float(df[col].mean()) if not pd.isna(df[col].mean()) else None
        
        schema['tables'][0]['columns'].append(col_info)
    
    return schema

@app.route('/api/upload-file', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Process based on file type
        df = None
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file)
        elif file.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file)
        elif file.filename.endswith('.json'):
            df = pd.read_json(file)
        else:
            return jsonify({'error': 'Unsupported file type. Please upload CSV, Excel, or JSON files.'}), 400
        
        # Clean column names
        df.columns = [col.strip().replace(' ', '_').lower() for col in df.columns]
        
        # Store the data
        table_name = file.filename.split('.')[0].replace(' ', '_').lower()
        uploaded_data[table_name] = df
        
        # Create SQLite table
        create_table_from_df(df, table_name)
        
        # Get schema with statistics
        schema = get_schema_from_df(df, table_name)
        
        # Add sample data preview
        sample_data = df.head(10).to_dict('records')
        
        # Convert all NumPy types to native Python types
        response_data = {
            'status': 'success',
            'schema': schema,
            'sample_data': sample_data,
            'row_count': len(df),
            'column_count': len(df.columns)
        }
        
        # Ensure all data is JSON serializable
        response_data = convert_numpy_types(response_data)
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/generate-sql', methods=['POST'])
def generate_sql():
    try:
        data = request.json
        schema_info = data['schema']
        user_query = data['query']
        model = data.get('model', 'gpt-3.5-turbo')
        
        # Create a detailed prompt with schema information
        schema_description = ""
        for table in schema_info['tables']:
            schema_description += f"\nTable: {table['name']}\n"
            schema_description += "Columns:\n"
            for col in table['columns']:
                col_desc = f"  - {col['name']} ({col['type']})"
                if col.get('nullable'):
                    col_desc += " [NULLABLE]"
                if col.get('unique_values'):
                    col_desc += f" [UNIQUE VALUES: {col['unique_values']}]"
                if col.get('min') is not None:
                    col_desc += f" [MIN: {col['min']}, MAX: {col['max']}, AVG: {col.get('mean', 'N/A'):.2f}]"
                schema_description += col_desc + "\n"
        
        prompt = f"""You are a SQL expert. Generate a SQL query based on the following request.

Database Schema:
{schema_description}

User Request: {user_query}

Important Instructions:
1. Generate ONLY the SQL query, no explanations or markdown
2. Use proper SQL syntax for SQLite
3. Table and column names should be lowercase with underscores
4. If aggregating data, use appropriate GROUP BY clauses
5. For sorting, default to DESC for numerical values unless specified otherwise
6. Include appropriate JOINs if multiple tables are mentioned
7. Use LIMIT for "top N" type queries
8. For date filtering, use SQLite date functions

SQL Query:"""

        # Call OpenAI API
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a SQL expert. Generate only valid SQL queries without any explanation or markdown formatting."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        sql_query = response.choices[0].message.content.strip()
        
        # Remove any markdown formatting if present
        sql_query = re.sub(r'```sql\s*', '', sql_query)
        sql_query = re.sub(r'```\s*', '', sql_query)
        sql_query = sql_query.strip()
        
        return jsonify({'sql': sql_query})
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/optimize-sql', methods=['POST'])
def optimize_sql():
    try:
        data = request.json
        sql_query = data['sql']
        schema_info = data.get('schema', {})
        model = data.get('model', 'gpt-3.5-turbo')
        
        prompt = f"""You are a SQL optimization expert. Analyze the following SQL query and provide optimization suggestions.

SQL Query:
{sql_query}

Please provide:
1. Performance optimization suggestions
2. Index recommendations
3. Query rewrite suggestions if applicable
4. Any potential issues with the query

Keep the response concise and actionable."""

        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a SQL optimization expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=500
        )
        
        suggestions = response.choices[0].message.content.strip()
        
        # Optionally generate an optimized version
        optimize_prompt = f"""Rewrite this SQL query for better performance:

{sql_query}

Only provide the optimized SQL query, no explanations."""

        optimize_response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a SQL optimization expert. Provide only optimized SQL queries."},
                {"role": "user", "content": optimize_prompt}
            ],
            temperature=0.1,
            max_tokens=500
        )
        
        optimized_sql = optimize_response.choices[0].message.content.strip()
        
        return jsonify({
            'suggestions': suggestions,
            'optimized_sql': optimized_sql
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/execute-query', methods=['POST'])
def execute_query():
    try:
        sql_query = request.json['sql']
        
        if not current_db_path:
            return jsonify({'error': 'No data loaded. Please upload a file first.'}), 400
        
        # Connect to SQLite and execute query
        conn = sqlite3.connect(current_db_path)
        conn.row_factory = sqlite3.Row  # This enables column access by name
        cursor = conn.cursor()
        
        # Execute the query with timing
        import time
        start_time = time.time()
        cursor.execute(sql_query)
        execution_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Fetch results
        results = cursor.fetchall()
        
        # Convert to list of dictionaries
        result_data = []
        if results:
            columns = [description[0] for description in cursor.description]
            for row in results:
                result_data.append(dict(zip(columns, row)))
        
        conn.close()
        
        return jsonify({
            'results': result_data,
            'column_names': columns if results else [],
            'row_count': len(result_data),
            'execution_time': round(execution_time, 2)
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/explain-sql', methods=['POST'])
def explain_sql():
    try:
        sql_query = request.json['sql']
        model = request.json.get('model', 'gpt-3.5-turbo')
        
        prompt = f"""Explain the following SQL query in simple, clear terms that a non-technical person can understand:

SQL Query:
{sql_query}

Please explain:
1. What this query does in plain language
2. Which tables and columns it uses
3. Any filtering conditions applied
4. How the data is sorted or grouped
5. What the expected output will be

Use bullet points and keep the explanation concise and easy to understand."""

        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful SQL expert who explains queries in simple, non-technical terms."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=500
        )
        
        explanation = response.choices[0].message.content.strip()
        
        return jsonify({'explanation': explanation})
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/schema-stats', methods=['GET'])
def get_schema_stats():
    try:
        if not current_db_path:
            return jsonify({'error': 'No data loaded'}), 400
        
        conn = sqlite3.connect(current_db_path)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()
        
        stats = {}
        for table in tables:
            table_name = table[0]
            
            # Get row count
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            row_count = cursor.fetchone()[0]
            
            # Get column info
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = cursor.fetchall()
            
            stats[table_name] = {
                'row_count': row_count,
                'column_count': len(columns),
                'columns': [{'name': col[1], 'type': col[2]} for col in columns]
            }
        
        conn.close()
        
        return jsonify({'stats': stats})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/connect-url', methods=['POST'])
def connect_url():
    try:
        data = request.json
        url = data.get('url', '')
        
        if not url:
            return jsonify({'error': 'No URL provided'}), 400
        
        # Try to download and process the file from URL
        import requests
        from io import BytesIO
        
        try:
            # Download the file
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Determine file type from URL or content
            df = None
            if url.endswith('.csv') or 'csv' in response.headers.get('content-type', ''):
                df = pd.read_csv(BytesIO(response.content))
            elif url.endswith(('.xlsx', '.xls')) or 'excel' in response.headers.get('content-type', ''):
                df = pd.read_excel(BytesIO(response.content))
            elif url.endswith('.json') or 'json' in response.headers.get('content-type', ''):
                df = pd.read_json(BytesIO(response.content))
            else:
                # Try to auto-detect format
                try:
                    df = pd.read_csv(BytesIO(response.content))
                except:
                    try:
                        df = pd.read_excel(BytesIO(response.content))
                    except:
                        df = pd.read_json(BytesIO(response.content))
            
            if df is None:
                return jsonify({'error': 'Could not parse data from URL. Please ensure the URL points to a CSV, Excel, or JSON file.'}), 400
            
            # Clean column names
            df.columns = [col.strip().replace(' ', '_').lower() for col in df.columns]
            
            # Store the data
            table_name = 'url_data'
            uploaded_data[table_name] = df
            
            # Create SQLite table
            create_table_from_df(df, table_name)
            
            # Get schema with statistics
            schema = get_schema_from_df(df, table_name)
            
            # Add sample data preview
            sample_data = df.head(10).fillna('').to_dict('records')  # Replace NaN with empty string for display
            
            # Convert all NumPy types to native Python types
            response_data = {
                'status': 'success',
                'schema': schema,
                'sample_data': sample_data,
                'row_count': len(df),
                'column_count': len(df.columns),
                'source_url': url
            }
            
            # Ensure all data is JSON serializable
            response_data = convert_numpy_types(response_data)
            
            return jsonify(response_data)
            
        except requests.exceptions.RequestException as e:
            return jsonify({'error': f'Failed to fetch data from URL: {str(e)}'}), 400
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/api/connect-api', methods=['POST'])
def connect_api():
    try:
        data = request.json
        api_url = data.get('url', '')
        api_key = data.get('apiKey', '')
        method = data.get('method', 'GET')
        
        if not api_url:
            return jsonify({'error': 'No API URL provided'}), 400
        
        import requests
        
        headers = {}
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
            headers['X-API-Key'] = api_key  # Alternative header format
        
        try:
            if method == 'GET':
                response = requests.get(api_url, headers=headers, timeout=30)
            else:
                response = requests.post(api_url, headers=headers, timeout=30)
            
            response.raise_for_status()
            
            # Try to parse JSON response
            json_data = response.json()
            
            # Convert to DataFrame
            if isinstance(json_data, list):
                df = pd.DataFrame(json_data)
            elif isinstance(json_data, dict):
                # Try to find the data array in the response
                for key in ['data', 'results', 'items', 'records']:
                    if key in json_data and isinstance(json_data[key], list):
                        df = pd.DataFrame(json_data[key])
                        break
                else:
                    # If no array found, try to create DataFrame from the dict
                    df = pd.DataFrame([json_data])
            else:
                return jsonify({'error': 'Unexpected API response format'}), 400
            
            # Clean column names
            df.columns = [col.strip().replace(' ', '_').lower() for col in df.columns]
            
            # Store the data
            table_name = 'api_data'
            uploaded_data[table_name] = df
            
            # Create SQLite table
            create_table_from_df(df, table_name)
            
            # Get schema with statistics
            schema = get_schema_from_df(df, table_name)
            
            # Add sample data preview
            sample_data = df.head(10).to_dict('records')
            
            # Convert all NumPy types to native Python types
            response_data = {
                'status': 'success',
                'schema': schema,
                'sample_data': sample_data,
                'row_count': len(df),
                'column_count': len(df.columns),
                'source_api': api_url
            }
            
            # Ensure all data is JSON serializable
            response_data = convert_numpy_types(response_data)
            
            return jsonify(response_data)
            
        except requests.exceptions.RequestException as e:
            return jsonify({'error': f'Failed to fetch data from API: {str(e)}'}), 400
        
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'openai_configured': bool(openai.api_key and openai.api_key != 'your-api-key-here')
    })

if __name__ == '__main__':
    print("=" * 50)
    print("SQL BI Agent Backend Starting...")
    print("=" * 50)
    
    if not openai.api_key or openai.api_key == 'your-api-key-here':
        print("WARNING: OpenAI API key not set!")
        print("Please set the OPENAI_API_KEY environment variable:")
        print("  Windows: set OPENAI_API_KEY=your-key-here")
        print("  Mac/Linux: export OPENAI_API_KEY=your-key-here")
    else:
        print("✓ OpenAI API key configured")
    
    print(f"✓ Server running on http://localhost:5000")
    print(f"✓ CORS enabled for all origins")
    print("=" * 50)
    
    app.run(debug=True, port=5000)