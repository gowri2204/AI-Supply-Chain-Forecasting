pipeline {
    agent any

    stages {

        stage('Check Python') {
            steps {
                bat 'python --version'
            }
        }

        stage('Install Dependencies') {
            steps {
                bat 'python -m pip install -r requirements.txt'
            }
        }

        stage('Run Unit Tests') {
            steps {
                bat 'python -m unittest discover -s tests -v'
            }
        }

    }

    post {
        success {
            echo 'All tests passed successfully!'
        }

        failure {
            echo 'Pipeline failed. Check the console output.'
        }
    }
}