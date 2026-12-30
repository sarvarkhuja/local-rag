import { ReactNode } from 'react';
import { Navigate } from 'react-router-dom';

interface AdminProtectedRouteProps {
    children: ReactNode;
}

export const AdminProtectedRoute = ({ children }: AdminProtectedRouteProps) => {
    // In a real app, this would check if the user is authenticated and has admin role
    // For now, we'll just return the children (allowing access for demo purposes)
    // You can implement proper authentication logic here

    const isAuthenticated = true; // Replace with actual auth check
    const isAdmin = true; // Replace with actual role check

    if (!isAuthenticated) {
        return <Navigate to="/auth" replace />;
    }

    if (!isAdmin) {
        return <Navigate to="/" replace />;
    }

    return <>{children}</>;
}; 