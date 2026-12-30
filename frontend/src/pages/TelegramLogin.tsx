import React, { useEffect, useState } from 'react';
import axios from 'axios';

// Define the Telegram user interface
interface TelegramUser {
    id: number;
    first_name: string;
    last_name?: string;
    username?: string;
    photo_url?: string;
    auth_date: number;
    hash: string;
}

// Extend the Window interface to include our custom property
declare global {
    interface Window {
        onTelegramAuth: (telegramUser: TelegramUser) => void;
    }
}

const TelegramLogin = ({ onLoginSuccess, onLoginError }) => {
    const [isLoading, setIsLoading] = useState(false);

    useEffect(() => {
        // Load Telegram widget script
        const script = document.createElement('script');
        script.src = 'https://telegram.org/js/telegram-widget.js?22';
        script.setAttribute('data-telegram-login', 'YOUR_BOT_USERNAME'); // Replace with your bot username
        script.setAttribute('data-size', 'large');
        script.setAttribute('data-onauth', 'onTelegramAuth');
        script.setAttribute('data-request-access', 'write');
        script.async = true;

        document.body.appendChild(script);

        // Define the callback function globally
        window.onTelegramAuth = handleTelegramAuth;

        return () => {
            // Cleanup
            document.body.removeChild(script);
            delete window.onTelegramAuth;
        };
    }, []);

    const handleTelegramAuth = async (telegramUser: TelegramUser) => {
        setIsLoading(true);

        try {
            // Prepare data according to your TelegramAuthSerializer
            const authData = {
                id: telegramUser.id,
                first_name: telegramUser.first_name,
                last_name: telegramUser.last_name || '',
                username: telegramUser.username || '',
                photo_url: telegramUser.photo_url || '',
                auth_date: telegramUser.auth_date,
                hash: telegramUser.hash
            };

            // Make API call to your Django backend
            const response = await axios.post('/api/users/telegram-sign-in', authData, {
                headers: {
                    'Content-Type': 'application/json',
                }
            });

            // Handle successful authentication
            const { access, refresh } = response.data;

            // Store tokens in localStorage or your preferred storage
            localStorage.setItem('access_token', access);
            localStorage.setItem('refresh_token', refresh);

            // Call success callback
            if (onLoginSuccess) {
                onLoginSuccess(response.data);
            }

        } catch (error) {
            console.error('Telegram login error:', error);

            if (onLoginError) {
                onLoginError(error.response?.data || error.message);
            }
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div className="telegram-login-container">
            <div id="telegram-login-widget"></div>
            {isLoading && (
                <div className="loading-spinner">
                    <p>Authenticating with Telegram...</p>
                </div>
            )}
        </div>
    );
};

export default TelegramLogin;