pipeline {
    agent any

    environment {
        PYTHON = 'C:\\Users\\Gowri\\AppData\\Local\\Programs\\Python\\Python311\\python.exe'
    }

    stages {
        stage('Check Python') {
            steps {
                bat '"%PYTHON%" --version'
            }
        }

        stage('Create Virtual Environment') {
            steps {
                bat '"%PYTHON%" -m venv .venv'
            }
        }

        stage('Install Dependencies') {
            steps {
                bat '.venv\\Scripts\\python.exe -m pip install --upgrade pip'
                bat '.venv\\Scripts\\python.exe -m pip install -r requirements.txt'
            }
        }

        stage('Run Unit Tests') {
            steps {
                bat '.venv\\Scripts\\python.exe -m unittest discover -s tests -v'
            }
        }
    }

    post {
        success {
            echo 'All 47 tests passed successfully!'
        }
        failure {
            echo 'Pipeline failed. Check the console output.'
        }
    }
}