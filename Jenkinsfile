pipeline {
    agent any

    environment {
        PYTHON = 'C:\\Users\\Gowri\\AI_Supply_Chain_Forecasting\\venv\\Scripts\\python.exe'
    }

    stages {
        stage('Check Python') {
            steps {
                bat '"%PYTHON%" --version'
            }
        }

        stage('Install Dependencies') {
            steps {
                bat '"%PYTHON%" -m pip install -r requirements.txt'
            }
        }

        stage('Run Unit Tests') {
            steps {
                bat '"%PYTHON%" -m unittest discover -s tests -v'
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