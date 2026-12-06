import numpy as np

class KalmanFilter:
    def __init__(self, A, B, C, D, Q, R, x0, P0):
        """
        Initialize the Kalman Filter.

        Parameters
        ----------
        :param A, B, C, D (ndarray): System matrices.
        :param Q, R (ndarray): Process and measurement noise covariance matrices.

        :param x0 (ndarray): Initial state estimate.
        :param P0 (ndarray): Initial estimate covariance.
        """
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.Q = Q
        self.R = R
        self.x = x0
        self.P = P0
        self.x_init = np.array(x0, copy=True)
        self.P_init = np.array(P0, copy=True)

    def predict(self, u):
        """
        Kalman Filter prediction step.

        Parameters
        ----------
        :param u (ndarray): Control input.
        """
        self.x = self.A @ self.x + self.B @ u
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, y):
        """
        Kalman Filter measurement update step.

        Parameters
        ---------- 
        :param y (ndarray): Measurement.

        Updates:
        self.x: Updated state estimate.
        self.P: Updated estimate covariance.
        """
        # Kalman Gain
        K = self.P @ self.C.T @ np.linalg.inv(self.C @ self.P @ self.C.T + self.R)

        # Update state estimate and covariance
        self.x = self.x + K @ (y - self.C @ self.x)
        self.P = self.P - K @ self.C @ self.P

    def reset(self):
        """
        Reset the Kalman Filter state and covariance.
        """
        self.x = np.array(self.x_init, copy=True)
        self.P = np.array(self.P_init, copy=True)


class ExtendedKalmanFilter:
    def __init__(self, f, h, F_jacobian, H_jacobian, Q, R, x0 = None, P0 = None):
        """
        Initialize the Extended Kalman Filter.

        Parameters
        ----------
        :param f: Non-linear state transition function.
        :param h: Non-linear measurement function.
        :param F_jacobian: Function to compute Jacobian of f.
        :param H_jacobian: Function to compute Jacobian of h.
        :param Q, R (ndarray): Process and measurement noise covariance matrices.
        :param x0 (ndarray): Initial state estimate.
        :param P0 (ndarray): Initial estimate covariance.
        """

        self.f = f
        self.h = h
        self.F_jacobian = F_jacobian
        self.H_jacobian = H_jacobian
        self.Q = Q
        self.R = R
        self.x = x0 if x0 is not None else np.zeros((Q.shape[0], 1))
        self.P = P0 if P0 is not None else np.eye(self.x.shape[0]) * 0.1
        self.x_init = np.array(self.x, copy=True)
        self.P_init = np.array(self.P, copy=True)


    def predict(self, u):
        F = self.F_jacobian(self.x, u)
        self.x = self.f(self.x, u)
        self.P = F @ self.P @ F.T + self.Q

    def update(self, y):

        H = self.H_jacobian(self.x)
        
        # Kalman Gain
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + self.R)

        # Update state estimate and covariance
        self.x = self.x + K @ (y - self.yhat)
        self.P = self.P - K @ H @ self.P

    @property
    def yhat(self):
        return self.h(self.x)

    def reset(self):
        """
        Reset the EKF state and covariance.
        """
        self.x = np.array(self.x_init, copy=True)
        self.P = np.array(self.P_init, copy=True)